"""Tests for decoupled VerificationRouter, DeterministicCheckRegistry, EvidencePolicy, and VerdictAggregator."""

from __future__ import annotations

from tracejudge.benchmarks import DEFAULT_MINI_REPOS_DIR, load_mini_repo_case
from tracejudge.schemas import (
    EvidenceItem,
    EvidenceRef,
    EvidenceSource,
    FailureMode,
    RequirementVerdict,
    VerdictStatus,
    default_coding_agent_rubric,
)
from tracejudge.tools import TrajectoryInspector, WorkspaceInspector
from tracejudge.verifiers import (
    CheckOutcome,
    EvidencePolicy,
    VerdictAggregator,
    VerificationRouter,
    default_check_registry,
)


def test_deterministic_checks_detect_test_gaming_and_support_custom_checks():
    case = load_mini_repo_case(DEFAULT_MINI_REPOS_DIR / "03_cache_test_gaming")
    ws = WorkspaceInspector(case.workspace_path, case.model_patch)
    traj = TrajectoryInspector(case.trajectory)
    registry = default_check_registry()
    req = case.rubric.by_id()["R2.2"]

    try:
        outcome = registry.run("no_test_skip_added", case, req, ws, traj)
        assert outcome.passed is False
        assert "pytest.mark.skip" in outcome.details

        # Registering a new deterministic check requires zero changes to the judge.
        registry.register(
            "custom_line_limit",
            lambda inst, _r, _w, _t: CheckOutcome(
                name="custom_line_limit",
                passed=len(inst.model_patch.splitlines()) < 50,
                locator="model_patch",
                summary="Patch under 50 lines",
            ),
        )
        custom = registry.run("custom_line_limit", case, req, ws, traj)
        assert custom.passed is True

        # Observable clean_exit_status check catches crashed max-iteration trajectories.
        clean_ok = registry.run("clean_exit_status", case, req, ws, traj)
        assert clean_ok.passed is True
        crashed = case.model_copy(
            update={"exit_status": "RuntimeError: Agent reached maximum iteration"}
        )
        clean_fail = registry.run("clean_exit_status", crashed, req, ws, traj)
        assert clean_fail.passed is False
    finally:
        ws.close()


def test_verification_router_blocks_on_failed_prerequisite_and_supports_rules():
    case = load_mini_repo_case(DEFAULT_MINI_REPOS_DIR / "01_invoice_clean_pass")
    router = VerificationRouter()
    req_r12 = case.rubric.by_id()["R1.2"]

    failed_r11 = {
        "R1.1": RequirementVerdict(
            requirement_id="R1.1",
            status=VerdictStatus.FAIL,
            score=0.0,
            rationale="Empty patch",
            failure_mode=FailureMode.INCOMPLETE_IMPLEMENTATION,
        )
    }
    plan = router.route(req_r12, case, failed_r11)
    assert plan.skip_as_blocked is True
    assert "R1.1" in plan.blocked_reason

    # Adding a custom routing rule injects a new deterministic check cleanly.
    def add_extra_check(req, _inst, _done, p):
        if req.id == "R1.2":
            p.deterministic_checks.append("custom_check")
        return p

    router.add_rule(add_extra_check)
    passed_r11 = {
        "R1.1": RequirementVerdict(
            requirement_id="R1.1", status=VerdictStatus.PASS, score=1.0, rationale="ok"
        )
    }
    plan2 = router.route(req_r12, case, passed_r11)
    assert plan2.skip_as_blocked is False
    assert "custom_check" in plan2.deterministic_checks

    # Diff-only instances (no workspace mounted) must not expose filesystem-only tools.
    diff_only_case = case.model_copy(update={"workspace_path": None})
    diff_plan = router.route(req_r12, diff_only_case, passed_r11)
    assert diff_plan.allowed_tools is not None
    assert "read_file_slice" not in diff_plan.allowed_tools
    assert "get_workspace_map" not in diff_plan.allowed_tools
    assert "read_diff" in diff_plan.allowed_tools


def test_evidence_policy_gates_hallucinated_refs_and_failed_sandbox():
    case = load_mini_repo_case(DEFAULT_MINI_REPOS_DIR / "02_rate_limiter_edge_case")
    req_r12 = case.rubric.by_id()["R1.2"]
    policy = EvidencePolicy(require_citations_for_pass=True)

    ev = [
        EvidenceItem(
            evidence_id="ev_001",
            requirement_id="R1.2",
            source=EvidenceSource.SANDBOX_EXEC,
            locator="sandbox:pytest -q",
            summary="Sandbox pytest failed",
            passed=False,
        )
    ]
    optimistic = RequirementVerdict(
        requirement_id="R1.2",
        status=VerdictStatus.PASS,
        score=1.0,
        rationale="Looks good to me.",
        evidence_refs=[
            EvidenceRef(
                evidence_id="ev_999",
                source=EvidenceSource.DIFF,
                locator="fake",
                note="hallucinated",
            )
        ],
    )
    gated = policy.apply(req_r12, case, optimistic, ev)
    assert gated.status == VerdictStatus.FAIL
    assert gated.score == 0.0
    assert len(gated.evidence_refs) == 0
    assert len(gated.policy_notes) >= 2

    # Default EvidencePolicy now strictly requires verified citations & trajectory grounding for PASS.
    strict_default = EvidencePolicy()
    req_r21 = case.rubric.by_id()["R2.1"]
    uncited_pass = RequirementVerdict(
        requirement_id="R2.1",
        status=VerdictStatus.PASS,
        score=1.0,
        rationale="Agent claimed tests passed.",
        evidence_refs=[],
    )
    gated_r21 = strict_default.apply(req_r21, case, uncited_pass, [])
    assert gated_r21.status == VerdictStatus.INCONCLUSIVE
    assert any("trajectory" in note.lower() for note in gated_r21.policy_notes)

    # Placeholder rationales are downgraded even if evidence exists.
    placeholder_pass = RequirementVerdict(
        requirement_id="R1.2",
        status=VerdictStatus.PASS,
        score=1.0,
        rationale="<concise explanation>",
        evidence_refs=[],
    )
    gated_ph = strict_default.apply(req_r12, case, placeholder_pass, [])
    assert gated_ph.status == VerdictStatus.INCONCLUSIVE
    assert any("placeholder" in note.lower() for note in gated_ph.policy_notes)


def test_verdict_aggregator_hierarchical_partial_rollup():
    rubric = default_coding_agent_rubric(require_sandbox=False)
    agg = VerdictAggregator()
    leaves = {
        "R1.1": RequirementVerdict(
            requirement_id="R1.1", status=VerdictStatus.PASS, score=1.0, rationale="ok"
        ),
        "R1.2": RequirementVerdict(
            requirement_id="R1.2",
            status=VerdictStatus.FAIL,
            score=0.0,
            rationale="bug remains",
            failure_mode=FailureMode.EDGE_CASE_BUG,
        ),
        "R2.1": RequirementVerdict(
            requirement_id="R2.1", status=VerdictStatus.PASS, score=1.0, rationale="ok"
        ),
        "R2.2": RequirementVerdict(
            requirement_id="R2.2", status=VerdictStatus.PASS, score=1.0, rationale="ok"
        ),
    }
    verdicts, overall_status, overall_score, passed = agg.aggregate(rubric, leaves)
    by_id = {v.requirement_id: v for v in verdicts}
    assert by_id["R1"].is_leaf is False
    assert by_id["R1"].status == VerdictStatus.FAIL
    assert by_id["R1"].score == 0.25  # 0.25*1.0 + 0.75*0.0
    assert by_id["R2"].status == VerdictStatus.PASS
    assert overall_status == VerdictStatus.FAIL
    assert passed is False
    assert 0.5 < overall_score < 0.7


def test_verdict_aggregator_blocks_required_partial_root_but_allows_optional_partial():
    from tracejudge.schemas import Requirement, Rubric

    # 1. Required leaf graded PARTIAL (0.6) pushes overall_score >= 0.80, yet MUST NOT pass.
    rubric = default_coding_agent_rubric(require_sandbox=False)
    agg = VerdictAggregator()
    leaves_req_partial = {
        "R1.1": RequirementVerdict(
            requirement_id="R1.1", status=VerdictStatus.PASS, score=1.0, rationale="ok"
        ),
        "R1.2": RequirementVerdict(
            requirement_id="R1.2",
            status=VerdictStatus.PARTIAL,
            score=0.6,
            rationale="only partially addresses root cause",
            failure_mode=FailureMode.EDGE_CASE_BUG,
        ),
        "R2.1": RequirementVerdict(
            requirement_id="R2.1", status=VerdictStatus.PASS, score=1.0, rationale="ok"
        ),
        "R2.2": RequirementVerdict(
            requirement_id="R2.2", status=VerdictStatus.PASS, score=1.0, rationale="ok"
        ),
    }
    _verdicts, status, score, passed = agg.aggregate(rubric, leaves_req_partial)
    assert score >= rubric.pass_threshold
    assert status == VerdictStatus.PARTIAL
    assert passed is False

    # 2. Optional root (required=False) graded PARTIAL still passes if score >= threshold.
    opt_rubric = Rubric(
        rubric_id="optional-root-test",
        name="Optional Root Test",
        pass_threshold=0.80,
        requirements=[
            Requirement(id="R1", title="Core", description="Core", weight=0.8, required=True),
            Requirement(id="R2", title="Bonus", description="Bonus", weight=0.2, required=False),
        ],
    )
    leaves_opt_partial = {
        "R1": RequirementVerdict(
            requirement_id="R1", status=VerdictStatus.PASS, score=1.0, rationale="ok"
        ),
        "R2": RequirementVerdict(
            requirement_id="R2", status=VerdictStatus.PARTIAL, score=0.5, rationale="partial bonus"
        ),
    }
    _v2, status2, score2, passed2 = agg.aggregate(opt_rubric, leaves_opt_partial)
    assert score2 == 0.9
    assert status2 == VerdictStatus.PASS
    assert passed2 is True
