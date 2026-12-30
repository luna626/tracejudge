"""Structured querying over OpenTelemetry-compatible agent trajectory spans."""

from __future__ import annotations

from tracejudge.schemas.telemetry import SpanStatusCode, TraceSpan, TrajectoryTrace


class TrajectoryInspector:
    """Implements targeted trajectory retrieval without dumping entire traces into context."""

    def __init__(self, trace: TrajectoryTrace) -> None:
        self.trace = trace

    def query_spans(
        self,
        *,
        role: str | None = None,
        tool_name: str | None = None,
        errors_only: bool = False,
        text_contains: str | None = None,
        start_index: int = 0,
        limit: int = 15,
    ) -> str:
        """Filter trajectory spans by role, tool name, error status, or substring."""
        if not self.trace.spans:
            return "Trajectory contains 0 spans."

        needle = text_contains.lower() if text_contains else None
        matched: list[tuple[int, TraceSpan]] = []

        for idx, span in enumerate(self.trace.spans):
            if idx < start_index:
                continue
            if role and str(span.attributes.get("agent.role", "")).lower() != role.lower():
                continue
            if (
                tool_name
                and tool_name.lower() not in str(span.attributes.get("tool.name", "")).lower()
            ):
                continue
            if errors_only and span.status.code != SpanStatusCode.ERROR:
                exit_code = span.attributes.get("process.exit_code")
                if exit_code in (None, 0):
                    continue
            if needle and needle not in _span_searchable_text(span):
                continue
            matched.append((idx, span))
            if len(matched) >= limit:
                break

        if not matched:
            return "No trajectory spans matched the query filters."

        lines = [f"Matched {len(matched)} span(s) out of {len(self.trace.spans)} total:"]
        for idx, span in matched:
            role_val = span.attributes.get("agent.role", "")
            tool_val = span.attributes.get("tool.name", "")
            cmd_val = span.attributes.get("process.command", "")
            exit_val = span.attributes.get("process.exit_code")
            preview = _span_preview(span, max_chars=240)
            tags = [
                f"role={role_val}" if role_val else "",
                f"tool={tool_val}" if tool_val else "",
                f"cmd={cmd_val}" if cmd_val else "",
                f"exit_code={exit_val}" if exit_val is not None else "",
                f"status={span.status.code.value}",
            ]
            tag_str = ", ".join(t for t in tags if t)
            lines.append(
                f"  [{idx}] span={span.span_id[:12]} name={span.name} ({tag_str}): {preview}"
            )
        return "\n".join(lines)

    def get_span_detail(self, span_ref: str, max_chars: int = 4000) -> str:
        """Inspect one span in full detail by integer index or span_id prefix."""
        span: TraceSpan | None = None
        if span_ref.isdigit():
            idx = int(span_ref)
            if 0 <= idx < len(self.trace.spans):
                span = self.trace.spans[idx]
        if span is None:
            for candidate in self.trace.spans:
                if candidate.span_id.startswith(span_ref):
                    span = candidate
                    break
        if span is None:
            return f"Span '{span_ref}' not found."

        lines = [
            f"Span {span.span_id} (name={span.name}, status={span.status.code.value}, duration={span.duration_ms:.1f}ms)"
        ]
        for k, v in span.attributes.items():
            rendered = str(v)
            if len(rendered) > 1200:
                rendered = rendered[:1180] + "... [truncated]"
            lines.append(f"  {k}: {rendered}")
        text = "\n".join(lines)
        return text[:max_chars]

    def verification_audit(self) -> dict[str, object]:
        """Summarize test commands executed in the trajectory vs. final agent claims."""
        test_runs: list[dict[str, object]] = []
        final_assistant_text = ""

        for idx, span in enumerate(self.trace.spans):
            role = str(span.attributes.get("agent.role", ""))
            content = str(span.attributes.get("message.content", ""))
            if role == "assistant" and content:
                final_assistant_text = content

            # Skip assistant tool-invocation spans (which have not executed yet and carry no exit code)
            # so test runs are counted once on their actual execution result span.
            if role == "assistant" and span.attributes.get("process.exit_code") is None:
                continue

            cmd = str(
                span.attributes.get("process.command", "")
                or span.attributes.get("tool.arguments", "")
            )
            tool = str(span.attributes.get("tool.name", ""))
            output = str(
                span.attributes.get("tool.output", "") or span.attributes.get("output.preview", "")
            )
            if any(
                k in cmd.lower() for k in ("pytest", "unittest", "nosetests", "python -m test")
            ) or (
                tool.lower() in ("bash", "terminal", "execute_bash", "run_command")
                and any(k in (cmd + output).lower() for k in ("pytest", "unittest", "nosetests"))
            ):
                exit_code = span.attributes.get("process.exit_code")
                if exit_code is None:
                    exit_code = 1 if span.status.code == SpanStatusCode.ERROR else 0
                test_runs.append(
                    {
                        "index": idx,
                        "span_id": span.span_id,
                        "command": cmd[:200],
                        "exit_code": exit_code,
                        "status": span.status.code.value,
                    }
                )

        failed_runs = sum(1 for r in test_runs if r["exit_code"] not in (None, 0))
        last_exit = test_runs[-1]["exit_code"] if test_runs else None
        return {
            "total_spans": len(self.trace.spans),
            "test_runs": test_runs,
            "failed_test_runs": failed_runs,
            "last_test_exit_code": last_exit,
            "final_assistant_excerpt": final_assistant_text[:400],
        }


def _span_searchable_text(span: TraceSpan) -> str:
    parts = [span.name, span.status.message]
    for k, v in span.attributes.items():
        parts.append(f"{k}={v}")
    return " ".join(parts).lower()


def _span_preview(span: TraceSpan, max_chars: int = 240) -> str:
    raw = str(
        span.attributes.get("output.preview")
        or span.attributes.get("tool.output")
        or span.attributes.get("message.content")
        or span.attributes.get("tool.arguments")
        or ""
    ).replace("\n", " ")
    if len(raw) > max_chars:
        return raw[: max_chars - 3] + "..."
    return raw
