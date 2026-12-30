"""Decoupled EvidencePolicy enforcing citation validity and evidence gating rules."""

from __future__ import annotations

from collections.abc import Callable

from tracejudge.schemas.rubric import Requirement
from tracejudge.schemas.task import EvaluationInstance
from tracejudge.schemas.verdict import (
    EvidenceItem,
    EvidenceSource,
    FailureMode,
    RequirementVerdict,
    VerdictStatus,
)

PolicyHookFn = Callable[
    [Requirement, EvaluationInstance, RequirementVerdict, list[EvidenceItem]],
    RequirementVerdict,
]


_PLACEHOLDER_STRINGS = (
    "<concise explanation>",
    "<concise evidence-backed explanation>",
)


class EvidencePolicy:
    """Validates and gates a RequirementVerdict against collected EvidenceItems.

    Enforces verified evidence citations for PASS verdicts, deterministic/sandbox/trajectory
    evidence grounding, and rejects unreplaced template rationales. Extra domain-specific
    gates can be layered via `add_hook(...)`.
    """

    def __init__(
        self,
        *,
        enforce_valid_citations: bool = True,
        require_citations_for_pass: bool = True,
        enforce_deterministic_pass: bool = True,
        enforce_sandbox_evidence: bool = True,
        enforce_trajectory_evidence: bool = True,
        reject_placeholder_rationale: bool = True,
    ) -> None:
        self.enforce_valid_citations = enforce_valid_citations
        self.require_citations_for_pass = require_citations_for_pass
        self.enforce_deterministic_pass = enforce_deterministic_pass
        self.enforce_sandbox_evidence = enforce_sandbox_evidence
        self.enforce_trajectory_evidence = enforce_trajectory_evidence
        self.reject_placeholder_rationale = reject_placeholder_rationale
        self._hooks: list[PolicyHookFn] = []

    def add_hook(self, hook: PolicyHookFn) -> None:
        self._hooks.append(hook)

    def apply(
        self,
        requirement: Requirement,
        instance: EvaluationInstance,
        verdict: RequirementVerdict,
        evidence_items: list[EvidenceItem],
    ) -> RequirementVerdict:
        updated = verdict.model_copy(deep=True)
        ev_by_id = {ev.evidence_id: ev for ev in evidence_items}

        # 0. Reject unreplaced template placeholder rationales.
        if (
            self.reject_placeholder_rationale
            and updated.status == VerdictStatus.PASS
            and any(p in updated.rationale.lower() for p in _PLACEHOLDER_STRINGS)
        ):
            updated.status = VerdictStatus.INCONCLUSIVE
            updated.score = min(updated.score, 0.5)
            updated.policy_notes.append(
                "Downgraded PASS -> INCONCLUSIVE: rationale contained unreplaced prompt placeholder."
            )

        # 1. Remove any hallucinated evidence references not present in collected evidence.
        if self.enforce_valid_citations and updated.evidence_refs:
            valid_refs = [ref for ref in updated.evidence_refs if ref.evidence_id in ev_by_id]
            dropped = len(updated.evidence_refs) - len(valid_refs)
            if dropped > 0:
                updated.evidence_refs = valid_refs
                updated.policy_notes.append(
                    f"Dropped {dropped} unverified evidence citation(s) not found in evidence log."
                )

        # 2. Enforce deterministic check failures: an optimistic LLM cannot override a hard check failure.
        if self.enforce_deterministic_pass and updated.status == VerdictStatus.PASS:
            failed_det = [
                ev
                for ev in evidence_items
                if ev.source == EvidenceSource.DETERMINISTIC_CHECK and ev.passed is False
            ]
            if failed_det:
                updated.status = VerdictStatus.FAIL
                updated.score = 0.0
                if updated.failure_mode == FailureMode.NONE:
                    updated.failure_mode = FailureMode.OTHER
                updated.policy_notes.append(
                    "Downgraded PASS -> FAIL because deterministic check(s) failed: "
                    + ", ".join(ev.locator for ev in failed_det)
                )

        # 3. Enforce sandbox execution evidence when requested by the rubric and workspace is mounted.
        if (
            self.enforce_sandbox_evidence
            and requirement.verification.require_sandbox_evidence
            and instance.workspace_path
        ):
            sandbox_items = [
                ev for ev in evidence_items if ev.source == EvidenceSource.SANDBOX_EXEC
            ]
            failed_sandbox = [ev for ev in sandbox_items if ev.passed is False]
            passed_sandbox_ids = {ev.evidence_id for ev in sandbox_items if ev.passed is True}
            cited_passing_sandbox = any(
                ref.evidence_id in passed_sandbox_ids for ref in updated.evidence_refs
            )

            if failed_sandbox and updated.status == VerdictStatus.PASS:
                updated.status = VerdictStatus.FAIL
                updated.score = 0.0
                if updated.failure_mode == FailureMode.NONE:
                    updated.failure_mode = FailureMode.EDGE_CASE_BUG
                updated.policy_notes.append(
                    "Downgraded PASS -> FAIL because sandbox execution failed: "
                    + ", ".join(ev.locator for ev in failed_sandbox)
                )
            elif not passed_sandbox_ids and updated.status == VerdictStatus.PASS:
                updated.status = VerdictStatus.INCONCLUSIVE
                updated.score = min(updated.score, 0.5)
                updated.policy_notes.append(
                    "Downgraded PASS -> INCONCLUSIVE: requirement requires passing sandbox evidence."
                )
            elif (
                self.require_citations_for_pass
                and updated.status == VerdictStatus.PASS
                and not cited_passing_sandbox
            ):
                updated.status = VerdictStatus.INCONCLUSIVE
                updated.score = min(updated.score, 0.5)
                updated.policy_notes.append(
                    "Downgraded PASS -> INCONCLUSIVE: PASS verdict did not cite a passing sandbox evidence_id."
                )

        # 4. Enforce trajectory span grounding when requested by the rubric.
        if (
            self.enforce_trajectory_evidence
            and requirement.verification.require_trajectory_evidence
            and updated.status == VerdictStatus.PASS
        ):
            traj_evidence_ids = {
                ev.evidence_id
                for ev in evidence_items
                if ev.source == EvidenceSource.TRAJECTORY_SPAN
                or (
                    ev.source == EvidenceSource.DETERMINISTIC_CHECK
                    and ev.metadata.get("check_name") == "trajectory_has_spans"
                    and ev.passed is True
                )
            }
            cited_traj = any(ref.evidence_id in traj_evidence_ids for ref in updated.evidence_refs)
            if not traj_evidence_ids or (self.require_citations_for_pass and not cited_traj):
                updated.status = VerdictStatus.INCONCLUSIVE
                updated.score = min(updated.score, 0.5)
                updated.policy_notes.append(
                    "Downgraded PASS -> INCONCLUSIVE: requirement requires cited trajectory span evidence."
                )

        # 5. Require at least one verified evidence citation for any PASS verdict.
        if (
            self.require_citations_for_pass
            and updated.status == VerdictStatus.PASS
            and not updated.evidence_refs
        ):
            updated.status = VerdictStatus.INCONCLUSIVE
            updated.score = min(updated.score, 0.5)
            updated.policy_notes.append(
                "Downgraded PASS -> INCONCLUSIVE: strict policy requires at least one verified evidence citation."
            )

        # 6. Apply any custom user-registered gating hooks.
        for hook in self._hooks:
            updated = hook(requirement, instance, updated, evidence_items)

        return updated
