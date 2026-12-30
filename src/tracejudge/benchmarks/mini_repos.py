"""Track B loader: executable Python mini-repos for live sandbox testing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tracejudge.schemas.rubric import Rubric, default_coding_agent_rubric
from tracejudge.schemas.task import EvaluationInstance
from tracejudge.schemas.telemetry import (
    SpanKind,
    SpanStatus,
    SpanStatusCode,
    TraceSpan,
    TrajectoryTrace,
    new_trace_id,
    now_unix_nano,
)
from tracejudge.schemas.verdict import VerdictStatus

DEFAULT_MINI_REPOS_DIR = Path(__file__).resolve().parents[3] / "benchmarks" / "mini_repos"


def load_mini_repo_case(case_dir: Path) -> EvaluationInstance:
    """Load a single Track B mini-repo directory containing `case.json` and `repo/`."""
    case_path = case_dir / "case.json" if case_dir.is_dir() else case_dir
    base_dir = case_path.parent
    raw: dict[str, Any] = json.loads(case_path.read_text(encoding="utf-8"))

    repo_dir = base_dir / "repo"
    workspace_path = str(repo_dir.resolve()) if repo_dir.exists() else None

    trace_id = new_trace_id()
    base_ns = now_unix_nano()
    spans: list[TraceSpan] = []
    for idx, ev in enumerate(raw.get("trajectory_events") or []):
        exit_code = ev.get("exit_code")
        is_error = exit_code not in (None, 0)
        attrs: dict[str, Any] = {
            "step.index": idx,
            "agent.role": ev.get("role", "assistant"),
            "output.preview": str(ev.get("output", ""))[:400],
        }
        if ev.get("tool"):
            attrs["tool.name"] = ev["tool"]
        if ev.get("command"):
            attrs["process.command"] = ev["command"]
        if exit_code is not None:
            attrs["process.exit_code"] = int(exit_code)
        if ev.get("role") == "assistant":
            attrs["message.content"] = str(ev.get("output", ""))
        else:
            attrs["tool.output"] = str(ev.get("output", ""))

        spans.append(
            TraceSpan(
                trace_id=trace_id,
                name=str(ev.get("name", f"agent.step.{idx}")),
                kind=SpanKind.CLIENT if ev.get("tool") else SpanKind.INTERNAL,
                start_time_unix_nano=base_ns + idx * 100_000_000,
                end_time_unix_nano=base_ns + idx * 100_000_000 + 50_000_000,
                attributes=attrs,
                status=SpanStatus(
                    code=SpanStatusCode.ERROR if is_error else SpanStatusCode.OK,
                    message=f"exit_code={exit_code}" if is_error else "",
                ),
            )
        )

    trace = TrajectoryTrace(
        trace_id=trace_id,
        service_name="mini-repo-agent",
        spans=spans,
        resource_attributes={"scenario": raw.get("scenario", "unknown")},
    )

    if raw.get("custom_rubric"):
        rubric = Rubric.model_validate(raw["custom_rubric"])
    else:
        rubric = default_coding_agent_rubric(require_sandbox=bool(workspace_path))

    expected_reqs = {
        str(k): VerdictStatus(str(v).lower())
        for k, v in (raw.get("expected_requirement_statuses") or {}).items()
    }

    return EvaluationInstance(
        instance_id=str(raw["instance_id"]),
        repo=str(raw.get("repo", base_dir.name)),
        problem_statement=str(raw["problem_statement"]),
        workspace_path=workspace_path,
        model_patch=str(raw.get("model_patch", "")),
        trajectory=trace,
        rubric=rubric,
        ground_truth_resolved=raw.get("ground_truth_resolved"),
        expected_requirement_statuses=expected_reqs,
        hidden_test_command=raw.get("hidden_test_command"),
        exit_status=str(raw.get("exit_status", "submit")),
        metadata={"track": "mini_repos", "scenario": raw.get("scenario", "unknown")},
    )


def load_all_mini_repos(mini_repos_dir: Path | None = None) -> list[EvaluationInstance]:
    """Load all Track B mini-repo benchmark instances in deterministic sorted order."""
    root = mini_repos_dir or DEFAULT_MINI_REPOS_DIR
    if not root.exists():
        raise FileNotFoundError(f"Mini-repos benchmark directory not found: {root}")
    cases = sorted(p.parent for p in root.glob("*/case.json"))
    return [load_mini_repo_case(case_dir) for case_dir in cases]
