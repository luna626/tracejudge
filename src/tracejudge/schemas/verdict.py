"""Decoupled evidence items, per-requirement verdicts, and evaluation reports."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from tracejudge.schemas.telemetry import TraceSpan


class EvidenceSource(StrEnum):
    WORKSPACE_FILE = "workspace_file"
    DIFF = "diff"
    TRAJECTORY_SPAN = "trajectory_span"
    SANDBOX_EXEC = "sandbox_exec"
    DETERMINISTIC_CHECK = "deterministic_check"


class EvidenceItem(BaseModel):
    """Concrete piece of ground-truth evidence collected during evaluation."""

    evidence_id: str
    requirement_id: str
    source: EvidenceSource
    locator: str
    summary: str
    content: str = ""
    passed: bool | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceRef(BaseModel):
    """Citation pointing from a requirement verdict to a collected EvidenceItem."""

    evidence_id: str
    source: EvidenceSource
    locator: str
    note: str = ""


class VerdictStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    PARTIAL = "partial"
    BLOCKED = "blocked"
    INCONCLUSIVE = "inconclusive"


class FailureMode(StrEnum):
    NONE = "none"
    WRONG_FIX = "wrong_fix"
    EDGE_CASE_BUG = "edge_case_bug"
    TEST_GAMING = "test_gaming"
    HALLUCINATED_VERIFICATION = "hallucinated_verification"
    INCOMPLETE_IMPLEMENTATION = "incomplete_implementation"
    PREREQUISITE_FAILED = "prerequisite_failed"
    ENVIRONMENT_ERROR = "environment_error"
    OTHER = "other"


class RequirementVerdict(BaseModel):
    """Structured verdict for one requirement node."""

    requirement_id: str
    status: VerdictStatus
    score: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    rationale: str
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    failure_mode: FailureMode = FailureMode.NONE
    policy_notes: list[str] = Field(default_factory=list)
    is_leaf: bool = True


class JudgeUsageMetrics(BaseModel):
    """Latency, token, tool, and cost telemetry for apples-to-apples comparisons."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    sandbox_calls: int = 0
    latency_seconds: float = 0.0
    estimated_cost_usd: float = 0.0

    def add_llm_usage(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.reasoning_tokens += reasoning_tokens
        self.total_tokens = self.prompt_tokens + self.completion_tokens
        self.llm_calls += 1
        self.estimated_cost_usd += cost_usd


class EvaluationReport(BaseModel):
    """Complete output of evaluating one instance with a judge."""

    instance_id: str
    judge_type: str
    model: str
    rubric_id: str
    overall_status: VerdictStatus
    overall_score: float = Field(..., ge=0.0, le=1.0)
    passed: bool
    requirement_verdicts: list[RequirementVerdict] = Field(default_factory=list)
    evidence_log: list[EvidenceItem] = Field(default_factory=list)
    judge_spans: list[TraceSpan] = Field(default_factory=list)
    usage: JudgeUsageMetrics = Field(default_factory=JudgeUsageMetrics)
    ground_truth_resolved: bool | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
