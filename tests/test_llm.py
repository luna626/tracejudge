"""Tests for reasoning parsing, rate limiting, NIM model validation, and MockLLMClient."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tracejudge.llm import (
    MockLLMClient,
    ModelNotFoundError,
    NIMClient,
    NIMConfig,
    SlidingWindowRateLimiter,
    estimate_llm_cost_usd,
    extract_json_object,
    is_chat_model_slug,
    strip_think_tags,
)


def test_strip_think_tags_and_extract_json():
    raw = '<think>Checking test output carefully.</think>\n```json\n{"status": "fail", "score": 0.0}\n```'
    cleaned, thoughts = strip_think_tags(raw)
    assert "Checking test output" in thoughts
    assert "<think>" not in cleaned

    parsed = extract_json_object(raw)
    assert parsed == {"status": "fail", "score": 0.0}


def test_extract_json_uses_reasoning_fallback_when_content_empty():
    reasoning = 'Final structured answer: {"status": "pass", "score": 1.0}'
    parsed = extract_json_object("", reasoning_fallback=reasoning)
    assert parsed["status"] == "pass"


def test_sliding_window_rate_limiter_waits_after_quota():
    now = [100.0]
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    limiter = SlidingWindowRateLimiter(
        max_requests=2, window_seconds=60.0, clock=fake_clock, sleeper=fake_sleep
    )
    assert limiter.acquire() == 0.0
    now[0] += 5.0
    assert limiter.acquire() == 0.0
    # Third request must wait 55s until the first timestamp ages out.
    waited = limiter.acquire()
    assert pytest.approx(waited, abs=0.05) == 55.0
    assert len(sleeps) == 1


def test_nim_client_dynamic_model_resolution(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "tracejudge.llm.nim_client.fetch_nim_models",
        lambda **_kwargs: [
            "deepseek-ai/deepseek-r1",
            "meta/llama-3.3-70b-instruct",
            "nvidia/llama-3.3-nemotron-super-49b-v1",
        ],
    )

    client = NIMClient(NIMConfig(api_key="nvapi-test", model="auto"))
    assert client.model == "meta/llama-3.3-70b-instruct"

    with pytest.raises(ModelNotFoundError, match="Closest active models"):
        NIMClient(NIMConfig(api_key="nvapi-test", model="meta/llama-3.3-70b-nonexistent"))


def test_nim_client_excludes_non_chat_models_from_auto(monkeypatch: pytest.MonkeyPatch):
    assert is_chat_model_slug("nvidia/nemotron-3.5-lightning-30b-a3b") is True
    assert is_chat_model_slug("nvidia/riva-translate-4b-instruct-v2") is False
    assert is_chat_model_slug("nvidia/llama-3.1-nemotron-safety-guard-8b-v3") is False
    assert is_chat_model_slug("nvidia/llama-3.2-nv-embedqa-1b-v1") is False

    monkeypatch.setattr(
        "tracejudge.llm.nim_client.fetch_nim_models",
        lambda **_kwargs: [
            "nvidia/llama-3.1-nemoguard-8b-topic-control",
            "nvidia/llama-3.2-nv-embedqa-1b-v1",
            "nvidia/riva-translate-4b-instruct-v2",
            "z-ai/glm-5.3-flash",
        ],
    )
    client = NIMClient(NIMConfig(api_key="nvapi-test", model="auto"))
    assert client.model == "z-ai/glm-5.3-flash"


def test_nim_client_consume_stream_assembles_reasoning_and_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        "tracejudge.llm.nim_client.fetch_nim_models",
        lambda **_kwargs: ["nvidia/nemotron-3.5-lightning-30b-a3b"],
    )
    client = NIMClient(NIMConfig(api_key="nvapi-test", model="auto"))

    chunks = [
        SimpleNamespace(
            model="nvidia/nemotron-3.5-lightning-30b-a3b",
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason=None,
                    delta=SimpleNamespace(
                        content=None,
                        reasoning_content="Checking diff first.",
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="call_1",
                                function=SimpleNamespace(
                                    name="read_file_slice", arguments='{"path": '
                                ),
                            )
                        ],
                    ),
                )
            ],
        ),
        SimpleNamespace(
            model="nvidia/nemotron-3.5-lightning-30b-a3b",
            usage=SimpleNamespace(
                prompt_tokens=120,
                completion_tokens=45,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=30),
            ),
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    delta=SimpleNamespace(
                        content="",
                        reasoning_content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id=None,
                                function=SimpleNamespace(name=None, arguments='"invoice.py"}'),
                            )
                        ],
                    ),
                )
            ],
        ),
    ]
    resp = client._consume_stream(iter(chunks), started=0.0)
    assert resp.reasoning_content == "Checking diff first."
    assert resp.finish_reason == "tool_calls"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "read_file_slice"
    assert resp.tool_calls[0].arguments == {"path": "invoice.py"}
    assert resp.prompt_tokens == 120
    assert resp.completion_tokens == 45
    assert resp.reasoning_tokens == 30


def test_extract_json_rejects_prompt_template_placeholder():
    draft_reasoning = (
        'Schema: {"requirement_verdicts": [{"requirement_id": "R1.1", "status": "pass", '
        '"rationale": "<concise explanation>"}]}'
    )
    with pytest.raises(ValueError, match="Could not extract valid JSON"):
        extract_json_object("", reasoning_fallback=draft_reasoning)


def test_reference_pricing_estimates_nonzero_for_nim_and_zero_for_mock():
    assert estimate_llm_cost_usd("mock/deterministic-judge-v1", 50_000, 10_000) == 0.0
    nim_cost = estimate_llm_cost_usd("nvidia/nemotron-3.5-lightning-30b-a3b", 50_000, 10_000)
    assert nim_cost > 0.0
    # Explicit override takes precedence.
    override = estimate_llm_cost_usd(
        "nvidia/nemotron-3.5-lightning-30b-a3b",
        1_000_000,
        1_000_000,
        explicit_input_per_1m=1.0,
        explicit_output_per_1m=2.0,
    )
    assert pytest.approx(override, abs=1e-6) == 3.0


def test_mock_llm_client_basic():
    llm = MockLLMClient()
    assert llm.list_models() == ["mock/deterministic-judge-v1"]
    resp = llm.chat([{"role": "user", "content": "Requirement ID: R1.1"}])
    assert '"requirement_id": "R1.1"' in resp.content
