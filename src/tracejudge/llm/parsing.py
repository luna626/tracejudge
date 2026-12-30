"""Utilities for parsing reasoning-model outputs and structured JSON verdicts."""

from __future__ import annotations

import json
import re
from typing import Any

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def strip_think_tags(text: str) -> tuple[str, str]:
    """Separate inline <think>...</think> blocks from visible assistant output."""
    if not text:
        return "", ""
    thoughts = [m.strip() for m in _THINK_BLOCK_RE.findall(text)]
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    return cleaned, "\n\n".join(thoughts)


_PLACEHOLDER_MARKERS = (
    "<concise explanation>",
    "<concise evidence-backed explanation>",
    "<leaf requirement id>",
    "<ev_xxx>",
)


def _looks_like_prompt_template(obj: dict[str, Any]) -> bool:
    """Reject placeholder JSON templates echoed inside reasoning_content."""
    serialized = json.dumps(obj).lower()
    return any(marker in serialized for marker in _PLACEHOLDER_MARKERS)


def extract_json_object(text: str, reasoning_fallback: str = "") -> dict[str, Any]:
    """Extract a valid non-template JSON object from model output (or reasoning fallback)."""
    candidates = [text]
    if reasoning_fallback:
        candidates.append(reasoning_fallback)

    for raw in candidates:
        if not raw:
            continue
        cleaned, _ = strip_think_tags(raw)
        stripped = cleaned.strip()

        # 1. Direct JSON parse.
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict) and not _looks_like_prompt_template(parsed):
                return parsed
        except json.JSONDecodeError:
            pass

        # 2. Fenced ```json { ... } ``` block.
        for match in _FENCED_JSON_RE.finditer(stripped):
            try:
                parsed = json.loads(match.group(1))
                if isinstance(parsed, dict) and not _looks_like_prompt_template(parsed):
                    return parsed
            except json.JSONDecodeError:
                continue

        # 3. Balanced top-level brace scan (last valid non-template object wins for CoT outputs).
        obj = _scan_balanced_json_objects(stripped)
        if obj is not None:
            return obj

    raise ValueError(f"Could not extract valid JSON object from model response: {text[:300]!r}")


def _scan_balanced_json_objects(text: str) -> dict[str, Any] | None:
    last_valid: dict[str, Any] | None = None
    depth = 0
    start: int | None = None
    in_string = False
    escape = False

    for idx, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                snippet = text[start : idx + 1]
                try:
                    parsed = json.loads(snippet)
                    if isinstance(parsed, dict) and not _looks_like_prompt_template(parsed):
                        last_valid = parsed
                except json.JSONDecodeError:
                    pass
                start = None

    return last_valid
