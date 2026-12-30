"""Transparent per-1M-token reference pricing for live LLM cost estimation."""

from __future__ import annotations

import os

# Reference cloud-hosted inference pricing (USD per 1M input / output tokens).
# Used when explicit rates are not supplied via NIMConfig or environment variables.
# Mock models always cost $0.0000.
REFERENCE_MODEL_PRICING_USD: tuple[tuple[str, tuple[float, float]], ...] = (
    ("nvidia/nemotron-3.5-lightning-30b", (0.15, 0.45)),
    ("nvidia/nemotron-3-nano", (0.15, 0.45)),
    ("nvidia/nemotron-3-ultra", (1.20, 3.60)),
    ("nvidia/llama-3.3-nemotron-super-49b", (0.35, 0.70)),
    ("qwen/qwen4-35b", (0.20, 0.60)),
    ("qwen/qwen2.5-coder-32b", (0.20, 0.60)),
    ("qwen/qwen3-235b", (0.60, 1.80)),
    ("meta/llama-3.3-70b", (0.40, 0.80)),
    ("meta/llama-3.1-70b", (0.40, 0.80)),
    ("deepseek-ai/deepseek-r1", (0.55, 2.19)),
    ("z-ai/glm", (0.15, 0.45)),
    ("minimaxai/minimax", (0.20, 0.60)),
    ("moonshotai/kimi", (0.50, 1.50)),
)

DEFAULT_LIVE_FALLBACK_PRICING_USD: tuple[float, float] = (0.20, 0.60)


def resolve_token_rates_usd(
    model: str,
    *,
    explicit_input_per_1m: float | None = None,
    explicit_output_per_1m: float | None = None,
) -> tuple[float, float, str]:
    """Return `(input_per_1m_usd, output_per_1m_usd, pricing_source)` for `model`."""
    if model.startswith("mock/"):
        return 0.0, 0.0, "mock_zero"

    if explicit_input_per_1m is not None or explicit_output_per_1m is not None:
        return (
            float(explicit_input_per_1m or 0.0),
            float(explicit_output_per_1m or 0.0),
            "explicit",
        )

    env_in = os.getenv("TRACEJUDGE_INPUT_COST_PER_1M")
    env_out = os.getenv("TRACEJUDGE_OUTPUT_COST_PER_1M")
    if env_in is not None or env_out is not None:
        return float(env_in or 0.0), float(env_out or 0.0), "env_override"

    lower = model.lower()
    for prefix, rates in REFERENCE_MODEL_PRICING_USD:
        if prefix in lower:
            return rates[0], rates[1], "reference_estimate"

    return (
        DEFAULT_LIVE_FALLBACK_PRICING_USD[0],
        DEFAULT_LIVE_FALLBACK_PRICING_USD[1],
        "reference_fallback",
    )


def estimate_llm_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    explicit_input_per_1m: float | None = None,
    explicit_output_per_1m: float | None = None,
) -> float:
    """Estimate USD cost for a single LLM call (completion_tokens includes reasoning tokens)."""
    in_rate, out_rate, _src = resolve_token_rates_usd(
        model,
        explicit_input_per_1m=explicit_input_per_1m,
        explicit_output_per_1m=explicit_output_per_1m,
    )
    cost = (prompt_tokens / 1_000_000.0) * in_rate + (completion_tokens / 1_000_000.0) * out_rate
    return round(cost, 8)
