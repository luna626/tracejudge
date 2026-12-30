"""LLM backends (NVIDIA NIM and deterministic Mock)."""

from tracejudge.llm.base import LLMClient, LLMResponse, LLMToolCall
from tracejudge.llm.mock_client import MockLLMClient
from tracejudge.llm.nim_client import (
    DEFAULT_NIM_BASE_URL,
    ModelNotFoundError,
    NIMClient,
    NIMConfig,
    fetch_nim_models,
    is_chat_model_slug,
)
from tracejudge.llm.parsing import extract_json_object, strip_think_tags
from tracejudge.llm.pricing import estimate_llm_cost_usd, resolve_token_rates_usd
from tracejudge.llm.rate_limit import SlidingWindowRateLimiter

__all__ = [
    "DEFAULT_NIM_BASE_URL",
    "LLMClient",
    "LLMResponse",
    "LLMToolCall",
    "MockLLMClient",
    "ModelNotFoundError",
    "NIMClient",
    "NIMConfig",
    "SlidingWindowRateLimiter",
    "estimate_llm_cost_usd",
    "extract_json_object",
    "fetch_nim_models",
    "is_chat_model_slug",
    "resolve_token_rates_usd",
    "strip_think_tags",
]
