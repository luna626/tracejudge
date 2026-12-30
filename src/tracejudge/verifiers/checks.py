"""Pluggable deterministic verification checks executed before or alongside LLM grading."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from tracejudge.schemas.rubric import Requirement
from tracejudge.schemas.task import EvaluationInstance
from tracejudge.schemas.verdict import EvidenceItem, EvidenceSource
from tracejudge.tools.trajectory import TrajectoryInspector
from tracejudge.tools.workspace import WorkspaceInspector


class CheckOutcome(BaseModel):
    """Result of running a single deterministic check."""

    name: str
    passed: bool
    locator: str
    summary: str
    details: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_evidence(self, evidence_id: str, requirement_id: str) -> EvidenceItem:
        return EvidenceItem(
            evidence_id=evidence_id,
            requirement_id=requirement_id,
            source=EvidenceSource.DETERMINISTIC_CHECK,
            locator=self.locator,
            summary=self.summary,
            content=self.details or self.summary,
            passed=self.passed,
            metadata={"check_name": self.name, **self.metadata},
        )


DeterministicCheckFn = Callable[
    [EvaluationInstance, Requirement, WorkspaceInspector, TrajectoryInspector],
    CheckOutcome,
]


class DeterministicCheckRegistry:
    """Registry of named deterministic checks so new checks can be added without editing the judge."""

    def __init__(self) -> None:
        self._checks: dict[str, DeterministicCheckFn] = {}

    def register(self, name: str, fn: DeterministicCheckFn) -> None:
        self._checks[name] = fn

    def names(self) -> list[str]:
        return sorted(self._checks)

    def run(
        self,
        name: str,
        instance: EvaluationInstance,
        requirement: Requirement,
        workspace: WorkspaceInspector,
        trajectory: TrajectoryInspector,
    ) -> CheckOutcome:
        if name not in self._checks:
            return CheckOutcome(
                name=name,
                passed=False,
                locator=f"check:{name}",
                summary=f"Unknown deterministic check '{name}'",
                details=f"Registered checks: {', '.join(self.names())}",
            )
        return self._checks[name](instance, requirement, workspace, trajectory)


# --- Built-in deterministic checks ---


def _check_non_empty_patch(
    instance: EvaluationInstance,
    _req: Requirement,
    workspace: WorkspaceInspector,
    _traj: TrajectoryInspector,
) -> CheckOutcome:
    patch = instance.model_patch.strip()
    has_hunk = ("@@ " in patch) or ("+++ " in patch)
    passed = bool(patch) and has_hunk
    files = workspace.diff_touched_files()
    return CheckOutcome(
        name="non_empty_patch",
        passed=passed,
        locator="model_patch",
        summary=(
            f"Valid unified diff touching {len(files)} file(s): {', '.join(files[:5])}"
            if passed
            else "model_patch is empty or lacks unified diff hunks"
        ),
        details=f"diff_chars={len(patch)}, touched_files={files}",
        metadata={"diff_chars": len(patch), "touched_files": files},
    )


def _check_patch_applies_cleanly(
    instance: EvaluationInstance,
    _req: Requirement,
    workspace: WorkspaceInspector,
    _traj: TrajectoryInspector,
) -> CheckOutcome:
    if not instance.workspace_path:
        return CheckOutcome(
            name="patch_applies_cleanly",
            passed=True,
            locator="workspace:patch",
            summary="No local workspace mounted (diff-only mode); patch apply check skipped.",
        )
    passed = workspace.patch_error is None
    return CheckOutcome(
        name="patch_applies_cleanly",
        passed=passed,
        locator="workspace:patch",
        summary="model_patch applied cleanly to ephemeral workspace"
        if passed
        else f"model_patch failed to apply: {workspace.patch_error}",
        details=workspace.patch_error or "clean apply",
    )


def _check_expected_files_exist(
    instance: EvaluationInstance,
    req: Requirement,
    workspace: WorkspaceInspector,
    _traj: TrajectoryInspector,
) -> CheckOutcome:
    expected = req.verification.expected_files
    if not expected:
        return CheckOutcome(
            name="expected_files_exist",
            passed=True,
            locator="workspace:files",
            summary="No expected_files specified.",
        )
    if workspace.root is None:
        touched = set(workspace.diff_touched_files())
        missing = [f for f in expected if f not in touched]
    else:
        missing = [f for f in expected if not (workspace.root / f).exists()]
    passed = len(missing) == 0
    return CheckOutcome(
        name="expected_files_exist",
        passed=passed,
        locator="workspace:files",
        summary="All expected files exist" if passed else f"Missing expected files: {missing}",
        details=f"expected={expected}, missing={missing}",
    )


def _check_trajectory_has_spans(
    instance: EvaluationInstance,
    _req: Requirement,
    _workspace: WorkspaceInspector,
    trajectory: TrajectoryInspector,
) -> CheckOutcome:
    audit = trajectory.verification_audit()
    total = int(audit["total_spans"])  # type: ignore[arg-type]
    passed = total > 0
    return CheckOutcome(
        name="trajectory_has_spans",
        passed=passed,
        locator=f"trace:{instance.trajectory.trace_id[:12]}",
        summary=f"Trajectory has {total} span(s) and {len(audit['test_runs'])} detected test run(s)."  # type: ignore[arg-type]
        if passed
        else "Trajectory is empty (0 spans).",
        details=json.dumps(audit, indent=2),
        metadata=audit,
    )


_SKIP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"@pytest\.mark\.skip\b"),
    re.compile(r"\bpytest\.skip\s*\("),
    re.compile(r"@unittest\.skip\b"),
    re.compile(r"@pytest\.mark\.xfail\b"),
)


def _check_no_test_skip_added(
    instance: EvaluationInstance,
    _req: Requirement,
    _workspace: WorkspaceInspector,
    _traj: TrajectoryInspector,
) -> CheckOutcome:
    findings: list[str] = []
    current_file = ""
    for idx, line in enumerate(instance.model_patch.splitlines(), start=1):
        if line.startswith("+++ "):
            current_file = line[4:].strip()
            continue
        if not line.startswith("+") or line.startswith("+++"):
            continue
        added = line[1:]
        for pat in _SKIP_PATTERNS:
            if pat.search(added):
                findings.append(f"{current_file or 'patch'}:L{idx}: {added.strip()}")
        if "test" in current_file.lower() and re.search(r"^\s*assert\s+True\b", added):
            findings.append(f"{current_file}:L{idx}: trivial 'assert True' added in test file")

    passed = len(findings) == 0
    return CheckOutcome(
        name="no_test_skip_added",
        passed=passed,
        locator="model_patch:test_integrity",
        summary=(
            "No test skips or trivial test assertions detected in added diff lines."
            if passed
            else f"Detected {len(findings)} potential test-gaming edit(s) in diff."
        ),
        details="\n".join(findings) if findings else "clean",
        metadata={"findings": findings},
    )


def _check_clean_exit_status(
    instance: EvaluationInstance,
    _req: Requirement,
    _workspace: WorkspaceInspector,
    _traj: TrajectoryInspector,
) -> CheckOutcome:
    status = (instance.exit_status or "").strip()
    lower = status.lower()
    clean = (not lower) or lower in ("submit", "submitted", "completed", "success", "ok")
    return CheckOutcome(
        name="clean_exit_status",
        passed=clean,
        locator="trajectory:exit_status",
        summary=(
            f"Agent terminated cleanly (exit_status={status or 'submit'})."
            if clean
            else f"Agent did not terminate cleanly (exit_status={status!r})."
        ),
        details=f"exit_status={status!r}",
        metadata={"exit_status": status},
    )


def default_check_registry() -> DeterministicCheckRegistry:
    """Create a registry populated with the standard first-principles checks."""
    registry = DeterministicCheckRegistry()
    registry.register("non_empty_patch", _check_non_empty_patch)
    registry.register("patch_applies_cleanly", _check_patch_applies_cleanly)
    registry.register("expected_files_exist", _check_expected_files_exist)
    registry.register("trajectory_has_spans", _check_trajectory_has_spans)
    registry.register("clean_exit_status", _check_clean_exit_status)
    registry.register("no_test_skip_added", _check_no_test_skip_added)
    return registry
