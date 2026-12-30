"""NVIDIA NIM OpenAI-compatible client with dynamic model discovery and reasoning support."""

from __future__ import annotations

import difflib
import json
import os
import time
from typing import Any

import httpx
from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError
from pydantic import BaseModel, Field

from tracejudge.llm.base import LLMResponse, LLMToolCall
from tracejudge.llm.parsing import strip_think_tags
from tracejudge.llm.pricing import estimate_llm_cost_usd
from tracejudge.llm.rate_limit import SlidingWindowRateLimiter

DEFAULT_NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"

# Ordered preference list intersected dynamically against live /v1/models output.
# Prioritizes fast, tool-calling chat/reasoning models verified on NVIDIA NIM.
PREFERRED_MODEL_CANDIDATES: tuple[str, ...] = (
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "meta/llama-3.3-70b-instruct",
    "qwen/qwen2.5-coder-32b-instruct",
    "qwen/qwen4-35b-a3b",
    "nvidia/llama-3.3-nemotron-super-49b-v1",
    "qwen/qwen3-235b-a22b",
    "deepseek-ai/deepseek-r1",
    "meta/llama-3.1-70b-instruct",
)

# Substrings identifying non-chat / specialized endpoints that must never be auto-selected.
NON_CHAT_MODEL_SUBSTRINGS: tuple[str, ...] = (
    "embed",
    "rerank",
    "clip",
    "translate",
    "riva",
    "guard",
    "safety",
    "topic-control",
    "pii",
    "detector",
    "calibration",
    "cosmos",
    "starcoder",
    "retriever",
)


def is_chat_model_slug(slug: str) -> bool:
    """Return True if a NIM model slug appears to be a general chat/reasoning LLM."""
    lower = slug.lower()
    return not any(marker in lower for marker in NON_CHAT_MODEL_SUBSTRINGS)


class ModelNotFoundError(RuntimeError):
    """Raised when a requested NIM model slug is not active on /v1/models."""


class NIMConfig(BaseModel):
    api_key: str | None = None
    base_url: str = DEFAULT_NIM_BASE_URL
    model: str = "auto"
    rpm: int = Field(default=38, ge=1)
    max_tokens: int = Field(default=4096, ge=256)
    timeout_seconds: float = Field(default=60.0, gt=0.0)
    max_retries: int = Field(default=5, ge=0)
    stream: bool = Field(
        default=True,
        description="Stream completions to avoid ReadTimeout while reasoning models emit long thoughts.",
    )
    enable_thinking: bool | None = Field(
        default=None,
        description="Optional thinking toggle passed via chat_template_kwargs when supported by NIM.",
    )
    verify_model_on_init: bool = True
    input_cost_per_1m_usd: float | None = None
    output_cost_per_1m_usd: float | None = None


def fetch_nim_models(
    api_key: str | None = None,
    base_url: str = DEFAULT_NIM_BASE_URL,
    timeout_seconds: float = 30.0,
) -> list[str]:
    """Query GET /v1/models on NVIDIA NIM and return sorted active model slugs."""
    load_dotenv()
    token = api_key or os.getenv("NVIDIA_API_KEY")
    if not token:
        raise ValueError(
            "NVIDIA_API_KEY is not set. Add it to .env or pass --mock for zero-cost mock mode."
        )
    url = base_url.rstrip("/") + "/models"
    with httpx.Client(timeout=timeout_seconds) as client:
        resp = client.get(url, headers={"Authorization": f"Bearer {token}"})
        resp.raise_for_status()
        payload = resp.json()
    data = payload.get("data", [])
    return sorted({item["id"] for item in data if isinstance(item, dict) and "id" in item})


class NIMClient:
    """Rate-limited NVIDIA NIM client supporting tool calls and reasoning_content."""

    def __init__(self, config: NIMConfig | None = None) -> None:
        load_dotenv()
        self.config = config or NIMConfig()
        api_key = self.config.api_key or os.getenv("NVIDIA_API_KEY")
        if not api_key:
            raise ValueError("NVIDIA_API_KEY is not set. Add it to .env or run with --mock.")
        self._api_key = api_key
        self._base_url = os.getenv("TRACEJUDGE_NIM_BASE_URL", self.config.base_url).rstrip("/")
        self._client = OpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=self.config.timeout_seconds,
            # Disable SDK-level retries so NIMClient's rate-limited retry loop is the single source of truth.
            max_retries=0,
        )
        self._limiter = SlidingWindowRateLimiter(max_requests=self.config.rpm, window_seconds=60.0)
        self._cached_models: list[str] | None = None

        requested_model = self.config.model
        if requested_model == "auto":
            requested_model = os.getenv("TRACEJUDGE_DEFAULT_MODEL", "").strip() or "auto"

        if self.config.verify_model_on_init or requested_model == "auto":
            self.model = self._resolve_active_model(requested_model)
        else:
            self.model = requested_model

    def list_models(self, refresh: bool = False) -> list[str]:
        if self._cached_models is None or refresh:
            self._cached_models = fetch_nim_models(
                api_key=self._api_key,
                base_url=self._base_url,
                timeout_seconds=min(self.config.timeout_seconds, 30.0),
            )
        return list(self._cached_models)

    def _resolve_active_model(self, requested: str) -> str:
        available = self.list_models()
        if not available:
            raise ModelNotFoundError(f"No models returned by {self._base_url}/models")

        if requested == "auto":
            for candidate in PREFERRED_MODEL_CANDIDATES:
                if candidate in available:
                    return candidate
            # Filter out embeddings, translation, guardrails, and vision detectors before fallback.
            chat_candidates = [slug for slug in available if is_chat_model_slug(slug)]
            for slug in chat_candidates:
                if any(tok in slug.lower() for tok in ("instruct", "chat", "reasoning", "flash")):
                    return slug
            if chat_candidates:
                return chat_candidates[0]
            return available[0]

        if requested in available:
            return requested

        close = difflib.get_close_matches(requested, available, n=5, cutoff=0.4)
        hint = f" Closest active models: {', '.join(close)}" if close else ""
        raise ModelNotFoundError(
            f"Requested NVIDIA NIM model '{requested}' is not active on {self._base_url}/models.{hint}"
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        effective_max_tokens = max_tokens or self.config.max_tokens
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": effective_max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        elif json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self.config.enable_thinking is not None:
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": self.config.enable_thinking}
            }

        use_stream = self.config.stream
        include_stream_usage = use_stream

        last_err: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            self._limiter.acquire()
            started = time.perf_counter()
            req_kwargs = dict(kwargs)
            if use_stream:
                req_kwargs["stream"] = True
                if include_stream_usage:
                    req_kwargs["stream_options"] = {"include_usage": True}

            try:
                if use_stream:
                    stream_iter = self._client.chat.completions.create(**req_kwargs)
                    resp = self._consume_stream(stream_iter, started)
                else:
                    completion = self._client.chat.completions.create(**req_kwargs)
                    elapsed = time.perf_counter() - started
                    resp = self._normalize_completion(completion, elapsed)

                # If a reasoning model exhausted max_tokens before emitting final content,
                # retry once with a larger token budget.
                if (
                    resp.finish_reason == "length"
                    and not resp.content.strip()
                    and not resp.tool_calls
                    and kwargs["max_tokens"] < 8192
                    and attempt < self.config.max_retries
                ):
                    kwargs["max_tokens"] = min(8192, kwargs["max_tokens"] * 2)
                    continue
                return resp
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                last_err = exc
                if attempt >= self.config.max_retries:
                    break
                retry_after = _parse_retry_after(exc)
                base_wait = (
                    5.0 * (2**attempt) if isinstance(exc, RateLimitError) else 2.0 ** (attempt + 1)
                )
                time.sleep(min(60.0, retry_after if retry_after is not None else base_wait))
            except APIStatusError as exc:
                last_err = exc
                # Fallback gracefully if an endpoint rejects stream_options, extra_body, or response_format.
                if exc.status_code == 400 and "extra_body" in kwargs:
                    kwargs.pop("extra_body", None)
                    continue
                if exc.status_code == 400 and include_stream_usage:
                    include_stream_usage = False
                    continue
                if exc.status_code == 400 and json_mode and "response_format" in kwargs:
                    kwargs.pop("response_format", None)
                    continue
                if (
                    exc.status_code in (429, 500, 502, 503, 504)
                    and attempt < self.config.max_retries
                ):
                    retry_after = _parse_retry_after(exc)
                    base_wait = (
                        5.0 * (2**attempt) if exc.status_code == 429 else 2.0 ** (attempt + 1)
                    )
                    time.sleep(min(60.0, retry_after if retry_after is not None else base_wait))
                    continue
                raise

        raise RuntimeError(
            f"NVIDIA NIM chat request failed for model '{self.model}' after retries: {last_err}"
        ) from last_err

    def _consume_stream(self, stream_iter: Any, started: float) -> LLMResponse:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_call_acc: dict[int, dict[str, str]] = {}
        finish_reason = "stop"
        model_name = self.model
        prompt_tokens = 0
        completion_tokens = 0
        reasoning_tokens = 0

        for chunk in stream_iter:
            if getattr(chunk, "model", None):
                model_name = str(chunk.model)

            usage = getattr(chunk, "usage", None)
            if usage is not None:
                prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or prompt_tokens)
                completion_tokens = int(getattr(usage, "completion_tokens", 0) or completion_tokens)
                details = getattr(usage, "completion_tokens_details", None)
                if details is not None:
                    reasoning_tokens = int(
                        getattr(details, "reasoning_tokens", 0) or reasoning_tokens
                    )

            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            choice = choices[0]
            if getattr(choice, "finish_reason", None):
                finish_reason = str(choice.finish_reason)

            delta = getattr(choice, "delta", None)
            if delta is None:
                continue

            if getattr(delta, "content", None):
                content_parts.append(str(delta.content))

            rc = getattr(delta, "reasoning_content", None)
            if rc is None and hasattr(delta, "model_extra") and isinstance(delta.model_extra, dict):
                rc = delta.model_extra.get("reasoning_content") or delta.model_extra.get(
                    "reasoning"
                )
            if rc:
                reasoning_parts.append(str(rc))

            for tc_delta in getattr(delta, "tool_calls", None) or []:
                idx = int(getattr(tc_delta, "index", 0) or 0)
                slot = tool_call_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if getattr(tc_delta, "id", None):
                    slot["id"] = str(tc_delta.id)
                fn = getattr(tc_delta, "function", None)
                if fn is not None:
                    if getattr(fn, "name", None):
                        slot["name"] += str(fn.name)
                    if getattr(fn, "arguments", None):
                        slot["arguments"] += str(fn.arguments)

        elapsed = time.perf_counter() - started
        raw_content = "".join(content_parts)
        reasoning_str = "".join(reasoning_parts)
        cleaned_content, inline_think = strip_think_tags(raw_content)
        if inline_think:
            reasoning_str = f"{reasoning_str}\n\n{inline_think}".strip()

        parsed_tool_calls: list[LLMToolCall] = []
        for idx in sorted(tool_call_acc):
            slot = tool_call_acc[idx]
            if not slot["name"]:
                continue
            raw_args = slot["arguments"] or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {"_raw_arguments": raw_args}
            parsed_tool_calls.append(
                LLMToolCall(
                    id=slot["id"] or f"call_{idx}",
                    name=slot["name"],
                    arguments=args if isinstance(args, dict) else {"value": args},
                )
            )

        cost = estimate_llm_cost_usd(
            model_name,
            prompt_tokens,
            completion_tokens,
            explicit_input_per_1m=self.config.input_cost_per_1m_usd,
            explicit_output_per_1m=self.config.output_cost_per_1m_usd,
        )

        return LLMResponse(
            content=cleaned_content,
            reasoning_content=reasoning_str,
            tool_calls=parsed_tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            model=model_name,
            finish_reason=finish_reason,
            latency_seconds=round(elapsed, 4),
            estimated_cost_usd=cost,
        )

    def _normalize_completion(self, completion: Any, elapsed: float) -> LLMResponse:
        choice = completion.choices[0]
        msg = choice.message
        raw_content = msg.content or ""
        reasoning = getattr(msg, "reasoning_content", None)
        if reasoning is None and hasattr(msg, "model_extra") and isinstance(msg.model_extra, dict):
            reasoning = msg.model_extra.get("reasoning_content") or msg.model_extra.get("reasoning")
        reasoning_str = str(reasoning or "")

        cleaned_content, inline_think = strip_think_tags(raw_content)
        if inline_think:
            reasoning_str = f"{reasoning_str}\n\n{inline_think}".strip()

        parsed_tool_calls: list[LLMToolCall] = []
        for tc in getattr(msg, "tool_calls", None) or []:
            raw_args = tc.function.arguments or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args = {"_raw_arguments": raw_args}
            parsed_tool_calls.append(
                LLMToolCall(
                    id=tc.id or f"call_{len(parsed_tool_calls)}",
                    name=tc.function.name,
                    arguments=args if isinstance(args, dict) else {"value": args},
                )
            )

        usage = getattr(completion, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        details = getattr(usage, "completion_tokens_details", None)
        reasoning_tokens = int(getattr(details, "reasoning_tokens", 0) or 0)

        resolved_model = getattr(completion, "model", None) or self.model
        cost = estimate_llm_cost_usd(
            resolved_model,
            prompt_tokens,
            completion_tokens,
            explicit_input_per_1m=self.config.input_cost_per_1m_usd,
            explicit_output_per_1m=self.config.output_cost_per_1m_usd,
        )

        return LLMResponse(
            content=cleaned_content,
            reasoning_content=reasoning_str,
            tool_calls=parsed_tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            model=resolved_model,
            finish_reason=str(getattr(choice, "finish_reason", "stop") or "stop"),
            latency_seconds=round(elapsed, 4),
            estimated_cost_usd=cost,
        )


def _parse_retry_after(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not raw:
        return None
    try:
        return max(1.0, float(raw))
    except ValueError:
        return None
