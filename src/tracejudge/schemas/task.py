"""Canonical evaluation input shared by AgentJudge and SinglePassJudge."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from tracejudge.schemas.rubric import Rubric, default_coding_agent_rubric
from tracejudge.schemas.telemetry import TrajectoryTrace
from tracejudge.schemas.verdict import VerdictStatus


class EvaluationInstance(BaseModel):
    """Self-contained evaluation task consumed identically by all judges."""

    instance_id: str
    repo: str = "unknown"
    problem_statement: str
    workspace_path: str | None = Field(
        default=None,
        description="Path to an executable local workspace (if available for Track B live sandbox).",
    )
    model_patch: str = ""
    trajectory: TrajectoryTrace = Field(default_factory=TrajectoryTrace)
    rubric: Rubric = Field(default_factory=default_coding_agent_rubric)
    ground_truth_resolved: bool | None = None
    expected_requirement_statuses: dict[str, VerdictStatus] = Field(
        default_factory=dict,
        description="Optional ground-truth leaf requirement statuses for fine-grained accuracy scoring.",
    )
    hidden_test_command: str | None = Field(
        default=None,
        description="Optional benchmark verifier command (e.g. pytest tests/test_hidden.py).",
    )
    exit_status: str = "submit"
    metadata: dict[str, Any] = Field(default_factory=dict)
