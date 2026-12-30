"""OpenTelemetry-compatible trajectory and judge telemetry span schemas."""

from __future__ import annotations

import secrets
import time
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


def new_trace_id() -> str:
    """Return a 32-character lowercase hex OTel trace ID."""
    return secrets.token_hex(16)


def new_span_id() -> str:
    """Return a 16-character lowercase hex OTel span ID."""
    return secrets.token_hex(8)


def now_unix_nano() -> int:
    """Return current UTC wall-clock timestamp in nanoseconds."""
    return time.time_ns()


class SpanKind(StrEnum):
    INTERNAL = "INTERNAL"
    CLIENT = "CLIENT"
    SERVER = "SERVER"
    PRODUCER = "PRODUCER"
    CONSUMER = "CONSUMER"


class SpanStatusCode(StrEnum):
    UNSET = "UNSET"
    OK = "OK"
    ERROR = "ERROR"


class SpanStatus(BaseModel):
    code: SpanStatusCode = SpanStatusCode.UNSET
    message: str = ""


class SpanEvent(BaseModel):
    name: str
    time_unix_nano: int = Field(default_factory=now_unix_nano)
    attributes: dict[str, Any] = Field(default_factory=dict)


class TraceSpan(BaseModel):
    """OpenTelemetry-compatible span representing a single agent or judge step."""

    trace_id: str = Field(default_factory=new_trace_id)
    span_id: str = Field(default_factory=new_span_id)
    parent_span_id: str | None = None
    name: str
    kind: SpanKind = SpanKind.INTERNAL
    start_time_unix_nano: int = Field(default_factory=now_unix_nano)
    end_time_unix_nano: int = Field(default_factory=now_unix_nano)
    attributes: dict[str, Any] = Field(default_factory=dict)
    events: list[SpanEvent] = Field(default_factory=list)
    status: SpanStatus = Field(default_factory=SpanStatus)

    @property
    def duration_ms(self) -> float:
        return max(0.0, (self.end_time_unix_nano - self.start_time_unix_nano) / 1_000_000.0)

    def to_otlp_dict(self) -> dict[str, Any]:
        """Serialize span into an OTLP/JSON-compatible dictionary."""
        return {
            "traceId": self.trace_id,
            "spanId": self.span_id,
            "parentSpanId": self.parent_span_id or "",
            "name": self.name,
            "kind": self.kind.value,
            "startTimeUnixNano": str(self.start_time_unix_nano),
            "endTimeUnixNano": str(self.end_time_unix_nano),
            "attributes": [
                {"key": k, "value": _to_otlp_any_value(v)} for k, v in self.attributes.items()
            ],
            "events": [
                {
                    "name": ev.name,
                    "timeUnixNano": str(ev.time_unix_nano),
                    "attributes": [
                        {"key": k, "value": _to_otlp_any_value(v)} for k, v in ev.attributes.items()
                    ],
                }
                for ev in self.events
            ],
            "status": {
                "code": self.status.code.value,
                "message": self.status.message,
            },
        }


class TrajectoryTrace(BaseModel):
    """Ordered collection of OTel-compatible spans for an agent trajectory."""

    trace_id: str = Field(default_factory=new_trace_id)
    service_name: str = "coding-agent"
    spans: list[TraceSpan] = Field(default_factory=list)
    resource_attributes: dict[str, Any] = Field(default_factory=dict)

    def to_otlp_json(self) -> dict[str, Any]:
        """Export full trace in OTLP/JSON resourceSpans format."""
        res_attrs = {"service.name": self.service_name, **self.resource_attributes}
        return {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {"key": k, "value": _to_otlp_any_value(v)} for k, v in res_attrs.items()
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "tracejudge", "version": "0.1.0"},
                            "spans": [span.to_otlp_dict() for span in self.spans],
                        }
                    ],
                }
            ]
        }

    def compact_summary(self, max_chars: int = 8000) -> str:
        """Render a deterministic, bounded text summary preserving head, key test/error, and tail spans."""
        total = len(self.spans)
        header = f"Trace {self.trace_id} ({total} spans):"
        if total == 0:
            return header

        formatted = [_format_compact_span(idx, span) for idx, span in enumerate(self.spans)]
        full = header + "\n" + "\n".join(formatted)
        if len(full) <= max_chars:
            return full

        # For long traces (e.g. 100+ step OpenHands trajectories), preserve:
        #   1) head context (first 6 spans),
        #   2) key verification/error spans in the middle, and
        #   3) tail spans (final edits, test runs, and final assistant claim).
        selected_indices: set[int] = set(range(min(6, total)))
        selected_indices.update(range(max(0, total - 12), total))
        for idx, span in enumerate(self.spans):
            if idx in selected_indices:
                continue
            cmd = str(
                span.attributes.get("process.command", "")
                or span.attributes.get("tool.arguments", "")
            ).lower()
            is_test = any(k in cmd for k in ("pytest", "unittest", "nosetests", "test"))
            is_err = span.status.code == SpanStatusCode.ERROR or span.attributes.get(
                "process.exit_code"
            ) not in (None, 0)
            if is_test or is_err:
                selected_indices.add(idx)

        ordered = sorted(selected_indices)
        # Keep tail priority if still over budget: include head (up to 4), then newest tail spans
        # (from the end backwards so the final assistant message & test run are never dropped), then middle.
        head_part = [i for i in ordered if i < 4]
        tail_part = list(reversed([i for i in ordered if i >= max(4, total - 10)]))
        mid_part = list(reversed([i for i in ordered if 4 <= i < max(4, total - 10)]))

        kept: set[int] = set()
        used = len(header) + 60
        for bucket in (head_part, tail_part, mid_part):
            for idx in bucket:
                cost = len(formatted[idx]) + 1
                if used + cost > max_chars:
                    continue
                kept.add(idx)
                used += cost

        lines: list[str] = [header]
        prev = -1
        for idx in sorted(kept):
            if prev != -1 and idx > prev + 1:
                lines.append(f"  ... ({idx - prev - 1} intermediate span(s) omitted) ...")
            lines.append(formatted[idx])
            prev = idx
        if prev < total - 1:
            lines.append(f"  ... ({total - 1 - prev} trailing span(s) omitted) ...")
        return "\n".join(lines)


def _format_compact_span(idx: int, span: TraceSpan) -> str:
    role = span.attributes.get("agent.role", "")
    tool = span.attributes.get("tool.name", "")
    exit_code = span.attributes.get("process.exit_code")
    content = str(
        span.attributes.get("output.preview")
        or span.attributes.get("message.content")
        or span.attributes.get("tool.output")
        or span.attributes.get("tool.arguments")
        or ""
    ).replace("\n", " ")
    if len(content) > 220:
        content = content[:217] + "..."
    meta = [p for p in [role, tool, f"exit={exit_code}" if exit_code is not None else ""] if p]
    meta_str = f" [{' | '.join(meta)}]" if meta else ""
    status_tag = f" ({span.status.code.value})" if span.status.code == SpanStatusCode.ERROR else ""
    return f"  [{idx}] {span.span_id[:8]} {span.name}{meta_str}{status_tag}: {content}"


def _to_otlp_any_value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, (list, tuple)):
        return {"arrayValue": {"values": [_to_otlp_any_value(v) for v in value]}}
    return {"stringValue": str(value)}
