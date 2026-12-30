"""Shared hierarchical verdict rollup and overall pass/fail aggregation."""

from __future__ import annotations

from tracejudge.schemas.rubric import Requirement, Rubric
from tracejudge.schemas.verdict import FailureMode, RequirementVerdict, VerdictStatus


class VerdictAggregator:
    """Aggregates leaf requirement verdicts up a hierarchical Rubric DAG.

    Shared identically by AgentJudge and SinglePassJudge so hierarchical rollup
    and pass/fail thresholds are apples-to-apples.
    """

    def aggregate(
        self,
        rubric: Rubric,
        leaf_verdicts: dict[str, RequirementVerdict],
    ) -> tuple[list[RequirementVerdict], VerdictStatus, float, bool]:
        """Compute parent rollups and overall (verdicts, status, score, passed)."""
        resolved: dict[str, RequirementVerdict] = {}
        ordered_reqs = rubric.topological_order()

        for req in ordered_reqs:
            children = rubric.children_of(req.id)
            if not children:
                verdict = leaf_verdicts.get(req.id)
                if verdict is None:
                    verdict = RequirementVerdict(
                        requirement_id=req.id,
                        status=VerdictStatus.INCONCLUSIVE,
                        score=0.0,
                        confidence=0.0,
                        rationale="Leaf requirement was not graded.",
                        failure_mode=FailureMode.OTHER,
                        is_leaf=True,
                    )
                resolved[req.id] = verdict
            else:
                resolved[req.id] = self._rollup_parent(req, children, resolved)

        # Overall score computed across top-level (root) requirements.
        roots = [req for req in rubric.requirements if req.parent_id is None]
        total_weight = sum(r.weight for r in roots) or 1.0
        overall_score = round(
            sum(resolved[r.id].score * r.weight for r in roots) / total_weight,
            4,
        )

        # Determine overall status: required roots must pass; optional roots contribute to score.
        required_roots_failed = any(
            r.required and resolved[r.id].status in (VerdictStatus.FAIL, VerdictStatus.BLOCKED)
            for r in roots
        )
        required_roots_inconclusive = any(
            r.required and resolved[r.id].status == VerdictStatus.INCONCLUSIVE for r in roots
        )
        required_roots_partial = any(
            r.required and resolved[r.id].status == VerdictStatus.PARTIAL for r in roots
        )
        any_inconclusive = any(resolved[r.id].status == VerdictStatus.INCONCLUSIVE for r in roots)

        if required_roots_failed:
            overall_status = VerdictStatus.FAIL
            passed = False
        elif required_roots_inconclusive:
            overall_status = VerdictStatus.INCONCLUSIVE
            passed = False
        elif required_roots_partial:
            overall_status = VerdictStatus.PARTIAL
            passed = False
        elif overall_score >= rubric.pass_threshold and not any_inconclusive:
            overall_status = VerdictStatus.PASS
            passed = True
        elif any_inconclusive:
            overall_status = VerdictStatus.INCONCLUSIVE
            passed = False
        elif overall_score > 0.0:
            overall_status = VerdictStatus.PARTIAL
            passed = False
        else:
            overall_status = VerdictStatus.FAIL
            passed = False

        ordered_verdicts = [resolved[req.id] for req in rubric.requirements]
        return ordered_verdicts, overall_status, overall_score, passed

    def _rollup_parent(
        self,
        parent: Requirement,
        children: list[Requirement],
        resolved: dict[str, RequirementVerdict],
    ) -> RequirementVerdict:
        child_verdicts = [resolved[c.id] for c in children]
        total_weight = sum(c.weight for c in children) or 1.0
        score = round(
            sum(resolved[c.id].score * c.weight for c in children) / total_weight,
            4,
        )
        confidence = round(
            sum(v.confidence for v in child_verdicts) / max(1, len(child_verdicts)),
            4,
        )

        required_failed = [
            c.id
            for c in children
            if c.required and resolved[c.id].status in (VerdictStatus.FAIL, VerdictStatus.BLOCKED)
        ]
        all_passed = all(v.status == VerdictStatus.PASS for v in child_verdicts)
        all_blocked = all(v.status == VerdictStatus.BLOCKED for v in child_verdicts)
        any_inconclusive = any(v.status == VerdictStatus.INCONCLUSIVE for v in child_verdicts)

        if all_blocked:
            status = VerdictStatus.BLOCKED
        elif required_failed:
            status = VerdictStatus.FAIL
        elif all_passed:
            status = VerdictStatus.PASS
        elif any_inconclusive:
            status = VerdictStatus.INCONCLUSIVE
        else:
            status = VerdictStatus.PARTIAL

        first_failure = next(
            (v.failure_mode for v in child_verdicts if v.failure_mode != FailureMode.NONE),
            FailureMode.NONE,
        )
        child_summary = ", ".join(
            f"{c.id}={resolved[c.id].status.value}({resolved[c.id].score:.2f})" for c in children
        )
        rationale = f"Rolled up from {len(children)} child requirement(s): {child_summary}."

        all_refs = [ref for v in child_verdicts for ref in v.evidence_refs]
        return RequirementVerdict(
            requirement_id=parent.id,
            status=status,
            score=score,
            confidence=confidence,
            rationale=rationale,
            evidence_refs=all_refs[:8],
            failure_mode=first_failure,
            is_leaf=False,
        )
