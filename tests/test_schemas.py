"""Tests for OTel span telemetry and hierarchical Rubric DAG validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from tracejudge.schemas import (
    Requirement,
    Rubric,
    SpanStatus,
    SpanStatusCode,
    TraceSpan,
    TrajectoryTrace,
    default_coding_agent_rubric,
)


def test_rubric_topological_order_children_before_parents():
    rubric = default_coding_agent_rubric(require_sandbox=True)
    ordered_ids = [r.id for r in rubric.topological_order()]
    assert ordered_ids.index("R1.1") < ordered_ids.index("R1.2")
    assert ordered_ids.index("R1.2") < ordered_ids.index("R1")
    assert ordered_ids.index("R2.1") < ordered_ids.index("R2")
    assert ordered_ids.index("R2.2") < ordered_ids.index("R2")


def test_rubric_rejects_cycles_and_unknown_refs():
    with pytest.raises(ValidationError, match="Cycle detected"):
        Rubric(
            rubric_id="cyclic",
            name="Cyclic",
            requirements=[
                Requirement(id="A", title="A", description="A", depends_on=["B"]),
                Requirement(id="B", title="B", description="B", depends_on=["A"]),
            ],
        )

    with pytest.raises(ValidationError, match="unknown parent"):
        Rubric(
            rubric_id="bad-parent",
            name="Bad Parent",
            requirements=[
                Requirement(id="A", title="A", description="A", parent_id="MISSING"),
            ],
        )


def test_otel_trace_otlp_json_export_and_compact_summary():
    span = TraceSpan(
        name="agent.run_tests",
        attributes={
            "agent.role": "tool",
            "tool.name": "bash",
            "process.exit_code": 1,
            "tool.output": "1 failed",
        },
        status=SpanStatus(code=SpanStatusCode.ERROR, message="exit_code=1"),
    )
    trace = TrajectoryTrace(trace_id=span.trace_id, spans=[span])

    otlp = trace.to_otlp_json()
    assert len(otlp["resourceSpans"]) == 1
    exported_spans = otlp["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len(exported_spans) == 1
    assert exported_spans[0]["name"] == "agent.run_tests"
    assert exported_spans[0]["status"]["code"] == "ERROR"

    summary = trace.compact_summary()
    assert "agent.run_tests" in summary
    assert "exit=1" in summary


def test_compact_summary_preserves_head_mid_errors_and_tail_on_long_traces():
    spans = []
    for i in range(60):
        is_mid_fail = i == 30
        spans.append(
            TraceSpan(
                name=f"step.{i}",
                attributes={
                    "agent.role": "tool" if is_mid_fail else "assistant",
                    "process.command": "pytest -q" if is_mid_fail else "",
                    "process.exit_code": 1 if is_mid_fail else None,
                    "output.preview": f"step output number {i} " + ("x" * 140),
                },
                status=SpanStatus(code=SpanStatusCode.ERROR if is_mid_fail else SpanStatusCode.OK),
            )
        )
    trace = TrajectoryTrace(spans=spans)
    summary = trace.compact_summary(max_chars=2500)
    assert "[0]" in summary
    assert "[59]" in summary
    assert "intermediate span(s) omitted" in summary
