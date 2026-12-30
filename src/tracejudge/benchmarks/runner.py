"""Benchmark orchestration with JSONL checkpoint/resume support."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal

from tracejudge.benchmarks.checkpoint import CheckpointStore
from tracejudge.benchmarks.metrics import ComparisonReport, compute_comparison
from tracejudge.judges.agent_judge import AgentJudge
from tracejudge.judges.single_pass_judge import SinglePassExecJudge, SinglePassJudge
from tracejudge.schemas.task import EvaluationInstance
from tracejudge.schemas.verdict import EvaluationReport

JudgeMode = Literal["agent", "single", "single_exec", "both", "all"]


def run_benchmark(
    instances: list[EvaluationInstance],
    *,
    agent_judge: AgentJudge | None = None,
    single_judge: SinglePassJudge | None = None,
    single_exec_judge: SinglePassExecJudge | None = None,
    mode: JudgeMode = "both",
    checkpoint_path: Path | None = None,
    resume: bool = False,
    on_result: Callable[[EvaluationReport, bool], None] | None = None,
) -> tuple[list[EvaluationReport], ComparisonReport]:
    """Run selected judge(s) across `instances` with atomic JSONL checkpoint/resume."""
    store = CheckpointStore(checkpoint_path) if checkpoint_path else None
    existing_reports: dict[tuple[str, str], EvaluationReport] = {}

    if store is not None:
        if resume:
            for rep in store.load_reports():
                existing_reports[(rep.instance_id, rep.judge_type)] = rep
        elif checkpoint_path is not None and checkpoint_path.exists():
            checkpoint_path.unlink()

    judges: list[tuple[str, AgentJudge | SinglePassJudge | SinglePassExecJudge]] = []
    if mode in ("agent", "both", "all"):
        if agent_judge is None:
            raise ValueError("agent_judge is required when mode is 'agent', 'both', or 'all'")
        judges.append((agent_judge.judge_type, agent_judge))
    if mode in ("single_exec", "all"):
        if single_exec_judge is None:
            raise ValueError("single_exec_judge is required when mode is 'single_exec' or 'all'")
        judges.append((single_exec_judge.judge_type, single_exec_judge))
    if mode in ("single", "both", "all"):
        if single_judge is None:
            raise ValueError("single_judge is required when mode is 'single', 'both', or 'all'")
        judges.append((single_judge.judge_type, single_judge))

    reports: list[EvaluationReport] = []
    for instance in instances:
        for jtype, judge in judges:
            key = (instance.instance_id, jtype)
            if resume and key in existing_reports:
                cached = existing_reports[key]
                reports.append(cached)
                if on_result:
                    on_result(cached, True)
                continue

            report = judge.evaluate(instance)
            if store is not None:
                store.append(report)
            reports.append(report)
            if on_result:
                on_result(report, False)

    comparison = compute_comparison(reports)
    return reports, comparison
