"""Abstract LLM client interfaces and response models."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class LLMToolCall(BaseModel):
    """Normalized tool call returned by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(BaseModel):
    """Normalized chat completion response with reasoning and usage metadata."""

    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[LLMToolCall] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    model: str = ""
    finish_reason: str = "stop"
    latency_seconds: float = 0.0
    estimated_cost_usd: float = 0.0


@runtime_checkable
class LLMClient(Protocol):
    """Minimal protocol implemented by NVIDIA NIM and Mock LLM backends."""

    model: str

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse: ...

    def list_models(self) -> list[str]: ...
