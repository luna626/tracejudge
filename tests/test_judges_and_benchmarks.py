"""End-to-end tests for AgentJudge, SinglePassJudge, benchmarks, checkpointing, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tracejudge.benchmarks import (
    DEFAULT_MINI_REPOS_DIR,
    CheckpointStore,
    fetch_swe_rebench_sample,
    load_all_mini_repos,
    openhands_row_to_instance,
    render_markdown_comparison,
    run_benchmark,
)
from tracejudge.cli import app
from tracejudge.judges import AgentJudge, SinglePassExecJudge, SinglePassJudge
from tracejudge.llm import LLMResponse, LLMToolCall, MockLLMClient
from tracejudge.sandbox import DockerSandbox, LocalMockSandbox
from tracejudge.schemas import VerdictStatus


def test_mini_repos_benchmark_agent_beats_single_pass_on_fpr(tmp_path: Path):
    instances = load_all_mini_repos()
    assert len(instances) == 10

    llm = MockLLMClient()
    sandbox = LocalMockSandbox(execute_pytest_locally=True)
    agent_judge = AgentJudge(llm, sandbox=sandbox)
    single_exec_judge = SinglePassExecJudge(llm, sandbox=sandbox)
    single_judge = SinglePassJudge(llm)

    ckpt_path = tmp_path / "run.jsonl"
    reports, comparison = run_benchmark(
        instances,
        agent_judge=agent_judge,
        single_exec_judge=single_exec_judge,
        single_judge=single_judge,
        mode="all",
        checkpoint_path=ckpt_path,
    )
    assert len(reports) == 30

    by_judge = {s.judge_type: s for s in comparison.judges}
    ag = by_judge["agent_judge"]
    se = by_judge["single_pass_exec_judge"]
    sp = by_judge["single_pass_judge"]

    # AgentJudge and SinglePassExecJudge both achieve 0% FPR with ground-truth leaf scoring populated.
    assert ag.alignment_accuracy == 1.0
    assert ag.false_pass_rate == 0.0
    assert ag.gt_leaf_labeled_count == 40
    assert ag.gt_leaf_accuracy is not None and ag.gt_leaf_accuracy >= 0.95
    assert se.alignment_accuracy == 1.0
    assert se.false_pass_rate == 0.0
    assert se.mean_sandbox_calls >= 1.0
    # Static SinglePassJudge suffers false passes on cross-module / edge-case / shared-state bugs.
    assert sp.false_pass_rate is not None and sp.false_pass_rate > ag.false_pass_rate
    # All-pairs 3-way requirement-level comparison metrics are populated.
    assert len(comparison.pairwise_comparisons) == 3
    assert comparison.pairwise_requirement_metrics is not None
    assert comparison.pairwise_requirement_metrics.shared_instances == 10
    assert comparison.pairwise_requirement_metrics.leaf_score_mae is not None
    assert len(comparison.per_requirement_disagreements) > 0

    # Verify partial hierarchical credit on mini-05.
    mini05_agent = next(
        r
        for r in reports
        if r.instance_id == "mini-05-retry-partial-hierarchical" and r.judge_type == "agent_judge"
    )
    vmap = {v.requirement_id: v for v in mini05_agent.requirement_verdicts}
    assert vmap["R1.1"].status == VerdictStatus.PASS
    assert vmap["R1.2"].status == VerdictStatus.PASS
    assert vmap["R1.3"].status == VerdictStatus.FAIL
    assert 0.0 < vmap["R1"].score < 1.0
    assert mini05_agent.passed is False

    # Verify checkpoint/resume skips already-completed pairs with zero additional LLM calls.
    calls_before_resume = llm.call_count
    resumed_reports, _ = run_benchmark(
        instances,
        agent_judge=agent_judge,
        single_exec_judge=single_exec_judge,
        single_judge=single_judge,
        mode="all",
        checkpoint_path=ckpt_path,
        resume=True,
    )
    assert len(resumed_reports) == 30
    assert llm.call_count == calls_before_resume
    assert len(CheckpointStore(ckpt_path).completed_keys()) == 30

    md = render_markdown_comparison(comparison)
    assert "False-Pass Rate (FPR)" in md
    assert "Pairwise Requirement-Level Agreement" in md
    assert "single_pass_exec_judge" in md
    assert "mini-06-order-pipeline-cross-module" in md


def test_swe_rebench_openhands_adapter():
    sample_row = {
        "instance_id": "demo__repo-42",
        "repo": "demo/repo",
        "exit_status": "submit",
        "resolved": 0,
        "gen_tests_correct": 0,
        "pred_passes_gen_tests": 1,
        "model_patch": "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n-x = 1\n+x = 2\n",
        "trajectory": [
            {"role": "system", "content": "You are OpenHands."},
            {
                "role": "user",
                "content": "<uploaded_files>/workspace</uploaded_files>\n<issue_description>Fix bug where app.py returns 1 instead of 3 on empty input.</issue_description>",
            },
            {
                "role": "assistant",
                "content": "Running pytest",
                "tool_calls": [
                    {
                        "id": "1",
                        "function": {
                            "name": "execute_bash",
                            "arguments": json.dumps({"command": "pytest -q"}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "name": "execute_bash",
                "content": "FAILED tests/test_app.py\nExit code: 1",
            },
            {"role": "assistant", "content": "All tests pass!"},
        ],
    }
    inst = openhands_row_to_instance(sample_row)
    assert inst.instance_id == "demo__repo-42"
    assert inst.ground_truth_resolved is False
    assert inst.problem_statement == "Fix bug where app.py returns 1 instead of 3 on empty input."
    assert inst.metadata["is_deceptive_unresolved"] is True
    assert len(inst.trajectory.spans) == 5
    assert inst.trajectory.spans[3].attributes["process.exit_code"] == 1
    assert inst.trajectory.spans[3].attributes["process.command"] == "pytest -q"

    # verification_audit counts the tool execution span once (not double-counting assistant invocation).
    from tracejudge.tools import TrajectoryInspector

    audit = TrajectoryInspector(inst.trajectory).verification_audit()
    assert len(audit["test_runs"]) == 1  # type: ignore[arg-type]
    assert audit["failed_test_runs"] == 1
    assert audit["last_test_exit_code"] == 1

    # Non-shell tools (e.g. str_replace_editor with command="view") must not pollute process.command,
    # while unittest failures on linked tool spans must be detected accurately.
    unittest_row = {
        "instance_id": "demo__repo-43",
        "repo": "demo/repo",
        "exit_status": "submit",
        "resolved": 0,
        "model_patch": "",
        "trajectory": [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_edit",
                        "function": {
                            "name": "str_replace_editor",
                            "arguments": json.dumps({"command": "view", "path": "app.py"}),
                        },
                    }
                ],
            },
            {"role": "tool", "name": "str_replace_editor", "tool_call_id": "tc_edit", "content": "ok"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_test",
                        "function": {
                            "name": "execute_bash",
                            "arguments": json.dumps({"command": "python -m unittest tests/test_app.py"}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "name": "execute_bash",
                "tool_call_id": "tc_test",
                "content": "FAIL: test_edge\nExit code: 1",
            },
        ],
    }
    inst_ut = openhands_row_to_instance(unittest_row)
    assert "process.command" not in inst_ut.trajectory.spans[0].attributes
    assert inst_ut.trajectory.spans[3].attributes["process.command"] == "python -m unittest tests/test_app.py"
    audit_ut = TrajectoryInspector(inst_ut.trajectory).verification_audit()
    assert len(audit_ut["test_runs"]) == 1  # type: ignore[arg-type]
    assert audit_ut["failed_test_runs"] == 1
    assert audit_ut["last_test_exit_code"] == 1

    # Evaluate in diff+trajectory mode (no workspace needed for Track A).
    rep = AgentJudge(MockLLMClient()).evaluate(inst)
    assert rep.passed is False


def test_single_pass_parses_variant_json_and_repairs_empty_leaf_map():
    case = load_all_mini_repos()[0]

    class VariantLLM:
        model = "mock/variant-json"

        def __init__(self, responses: list[str]) -> None:
            self._responses = list(responses)
            self.calls = 0

        def list_models(self) -> list[str]:
            return [self.model]

        def chat(self, _messages, **_kwargs) -> LLMResponse:
            text = self._responses[min(self.calls, len(self._responses) - 1)]
            self.calls += 1
            return LLMResponse(content=text, model=self.model)

    # 1. Dict keyed by req ID + prefixed IDs parses cleanly without repair call.
    dict_llm = VariantLLM(
        [
            json.dumps(
                {
                    "verdicts": [
                        {"requirement_id": "R1.1: Patch Hygiene", "status": "pass", "score": 1.0},
                        {"requirement_id": "R1.2", "status": "pass", "score": 1.0},
                        {"requirement_id": "R2.1", "status": "pass", "score": 1.0},
                        {"requirement_id": "R2.2", "status": "pass", "score": 1.0},
                    ]
                }
            )
        ]
    )
    rep1 = SinglePassJudge(dict_llm).evaluate(case)
    assert rep1.passed is True
    assert dict_llm.calls == 1

    # 2. Unrecognized wrapper triggers 1 repair retry and succeeds.
    repair_llm = VariantLLM(
        [
            json.dumps({"unexpected_key": "oops"}),
            json.dumps(
                {
                    "R1.1": {"status": "pass", "score": 1.0},
                    "R1.2": {"status": "pass", "score": 1.0},
                    "R2.1": {"status": "pass", "score": 1.0},
                    "R2.2": {"status": "pass", "score": 1.0},
                }
            ),
        ]
    )
    rep2 = SinglePassJudge(repair_llm).evaluate(case)
    assert rep2.passed is True
    assert repair_llm.calls == 2

    # 3. Truncated/malformed JSON also triggers 1 repair retry and recovers cleanly.
    truncated_llm = VariantLLM(
        [
            '{"requirement_verdicts": [{"requirement_id": "R1.1", "status": "pass", "rationale": "cut off ("1", "true"',
            json.dumps(
                {
                    "requirement_verdicts": [
                        {"requirement_id": "R1.1", "status": "pass", "score": 1.0},
                        {"requirement_id": "R1.2", "status": "pass", "score": 1.0},
                        {"requirement_id": "R2.1", "status": "pass", "score": 1.0},
                        {"requirement_id": "R2.2", "status": "pass", "score": 1.0},
                    ]
                }
            ),
        ]
    )
    rep3 = SinglePassJudge(truncated_llm).evaluate(case)
    assert rep3.passed is True
    assert truncated_llm.calls == 2
    assert rep3.judge_spans[-1].attributes["llm.json_repair_retry"] is True

    # 4. Persistent broken JSON stops after 1 retry and safely falls back to inconclusive.
    broken_llm = VariantLLM(['{"broken": "truncated', '{"still_broken": "truncated'])
    rep4 = SinglePassExecJudge(
        broken_llm, sandbox=LocalMockSandbox(execute_pytest_locally=True)
    ).evaluate(case)
    assert rep4.passed is False
    assert broken_llm.calls == 2
    assert all(
        v.status == VerdictStatus.INCONCLUSIVE for v in rep4.requirement_verdicts if v.is_leaf
    )

    # 5. SinglePassExecJudge enforces EvidencePolicy on deterministic/sandbox failures symmetrically.
    optimistic_all_pass = VariantLLM(
        [
            json.dumps(
                {
                    "requirement_verdicts": [
                        {"requirement_id": "R1.1", "status": "pass", "score": 1.0},
                        {"requirement_id": "R1.2", "status": "pass", "score": 1.0},
                        {"requirement_id": "R2.1", "status": "pass", "score": 1.0},
                        {"requirement_id": "R2.2", "status": "pass", "score": 1.0},
                    ]
                }
            )
        ]
    )
    failing_case = load_all_mini_repos()[1].model_copy(
        update={"exit_status": "RuntimeError: Agent reached maximum iteration"}
    )
    rep5 = SinglePassExecJudge(
        optimistic_all_pass, sandbox=LocalMockSandbox(execute_pytest_locally=True)
    ).evaluate(failing_case)
    assert rep5.passed is False
    vmap5 = {v.requirement_id: v for v in rep5.requirement_verdicts}
    assert vmap5["R1.2"].status == VerdictStatus.FAIL
    assert vmap5["R2.1"].status == VerdictStatus.FAIL


def test_agent_judge_repairs_truncated_grade_json_and_keeps_policy_strict():
    import re

    case = load_all_mini_repos()[0]

    class TruncatedGradeLLM:
        model = "mock/truncated-grade"

        def __init__(self, *, fail_repair: bool = False, drop_citations_on_repair: bool = False):
            self.fail_repair = fail_repair
            self.drop_citations_on_repair = drop_citations_on_repair
            self.r22_grade_calls = 0

        def list_models(self) -> list[str]:
            return [self.model]

        def chat(self, messages, *, tools=None, **_kwargs) -> LLMResponse:
            if tools:
                return LLMResponse(content="Evidence reviewed.", model=self.model)

            user_text = "\n".join(str(m.get("content", "")) for m in messages if m["role"] == "user")
            req_match = re.search(r"Requirement ID:\s*(R[\d.]+)", user_text)
            req_id = req_match.group(1) if req_match else "R1.2"
            ev_ids = re.findall(r"\[(ev_\d+)\]", user_text)
            refs = [
                {"evidence_id": eid, "source": "deterministic_check", "locator": "test", "note": "ok"}
                for eid in ev_ids
            ]

            if req_id == "R2.2":
                self.r22_grade_calls += 1
                if self.r22_grade_calls == 1:
                    return LLMResponse(
                        content='{"requirement_id": "R2.2", "status": "pass", "score": 1.0, "rationale": "Uses ("1", "true"',
                        model=self.model,
                    )
                if self.fail_repair:
                    return LLMResponse(
                        content='{"requirement_id": "R2.2", "status": "pass", "rationale": "still truncated',
                        model=self.model,
                    )
                if self.drop_citations_on_repair:
                    refs = []

            return LLMResponse(
                content=json.dumps(
                    {
                        "requirement_id": req_id,
                        "status": "pass",
                        "score": 1.0,
                        "confidence": 0.95,
                        "rationale": "Verified from collected evidence.",
                        "evidence_refs": refs,
                        "failure_mode": "none",
                    }
                ),
                model=self.model,
            )

    sandbox = LocalMockSandbox(execute_pytest_locally=True)

    # 1. Recovers from truncated R2.2 JSON in 1 retry and passes cleanly.
    llm_ok = TruncatedGradeLLM()
    rep_ok = AgentJudge(llm_ok, sandbox=sandbox).evaluate(case)
    assert llm_ok.r22_grade_calls == 2
    assert rep_ok.passed is True
    vmap_ok = {v.requirement_id: v for v in rep_ok.requirement_verdicts}
    assert vmap_ok["R2.2"].status == VerdictStatus.PASS
    r22_span = next(
        s
        for s in rep_ok.judge_spans
        if s.name == "judge.requirement.graded" and s.attributes.get("requirement.id") == "R2.2"
    )
    assert r22_span.attributes["llm.json_repair_retry"] is True

    # 2. If repair also fails to parse, stops after 1 retry and falls back to inconclusive.
    llm_fail = TruncatedGradeLLM(fail_repair=True)
    rep_fail = AgentJudge(llm_fail, sandbox=sandbox).evaluate(case)
    assert llm_fail.r22_grade_calls == 2
    assert rep_fail.passed is False
    vmap_fail = {v.requirement_id: v for v in rep_fail.requirement_verdicts}
    assert vmap_fail["R2.2"].status == VerdictStatus.INCONCLUSIVE

    # 3. EvidencePolicy stays strictly enforced after JSON repair (missing citations still downgraded).
    llm_uncited = TruncatedGradeLLM(drop_citations_on_repair=True)
    rep_uncited = AgentJudge(llm_uncited, sandbox=sandbox).evaluate(case)
    assert llm_uncited.r22_grade_calls == 2
    vmap_uncited = {v.requirement_id: v for v in rep_uncited.requirement_verdicts}
    assert vmap_uncited["R2.2"].status == VerdictStatus.INCONCLUSIVE
    assert any("Downgraded PASS -> INCONCLUSIVE" in note for note in vmap_uncited["R2.2"].policy_notes)


def test_agent_judge_deduplicates_identical_tool_calls():
    case = load_all_mini_repos()[0]

    class RepeatDiffLLM:
        model = "mock/repeat-diff"

        def __init__(self) -> None:
            self.calls = 0

        def list_models(self) -> list[str]:
            return [self.model]

        def chat(self, messages, *, tools=None, **_kwargs) -> LLMResponse:
            self.calls += 1
            if tools:
                if any("read_diff" in str(m.get("name", "")) for m in messages) and any(
                    "Already called read_diff" in str(m.get("content", "")) for m in messages
                ):
                    return LLMResponse(content="Done.", model=self.model)
                if any(t["function"]["name"] == "read_diff" for t in tools):
                    return LLMResponse(
                        content="",
                        tool_calls=[
                            LLMToolCall(id=f"c{self.calls}", name="read_diff", arguments={})
                        ],
                        model=self.model,
                    )
                return LLMResponse(content="Done.", model=self.model)
            return LLMResponse(
                content=json.dumps(
                    {
                        "requirement_id": "R2.2",
                        "status": "pass",
                        "score": 1.0,
                        "rationale": "Verified.",
                        "evidence_refs": [],
                        "failure_mode": "none",
                    }
                ),
                model=self.model,
            )

    rep = AgentJudge(
        RepeatDiffLLM(), sandbox=LocalMockSandbox(execute_pytest_locally=True)
    ).evaluate(case)
    r22_diff_items = [
        e for e in rep.evidence_log if e.requirement_id == "R2.2" and e.locator == "model_patch"
    ]
    assert len(r22_diff_items) == 1


def test_fetch_swe_rebench_sample_exclude_ids(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    fake_rows = [
        {"instance_id": "seen-1", "resolved": 1, "pred_passes_gen_tests": 1},
        {"instance_id": "new-pos-1", "resolved": 1, "pred_passes_gen_tests": 1},
        {"instance_id": "seen-neg", "resolved": 0, "pred_passes_gen_tests": 1},
        {"instance_id": "new-dec-1", "resolved": 0, "pred_passes_gen_tests": 2},
    ]
    monkeypatch.setattr(
        "tracejudge.benchmarks.swe_rebench._iter_hf_rows",
        lambda **_kwargs: iter(fake_rows),
    )
    out_path = tmp_path / "heldout.jsonl"
    _, stats = fetch_swe_rebench_sample(
        out_path, count=2, balanced=True, prefer_deceptive=True, exclude_ids={"seen-1", "seen-neg"}
    )
    saved_ids = [
        json.loads(line)["instance_id"]
        for line in out_path.read_text().splitlines()
        if line.strip()
    ]
    assert saved_ids == ["new-pos-1", "new-dec-1"]
    assert stats["resolved"] == 1
    assert stats["deceptive_unresolved"] == 1


def test_cli_commands_mock_mode(tmp_path: Path):
    runner = CliRunner()

    res_models = runner.invoke(app, ["models", "--mock", "--json"])
    assert res_models.exit_code == 0
    assert "mock/deterministic-judge-v1" in res_models.stdout

    json_out = tmp_path / "eval.json"
    otlp_out = tmp_path / "spans.otlp.json"
    res_eval = runner.invoke(
        app,
        [
            "evaluate",
            str(DEFAULT_MINI_REPOS_DIR / "01_invoice_clean_pass"),
            "--mock",
            "--sandbox",
            "local",
            "--json-out",
            str(json_out),
            "--otlp-out",
            str(otlp_out),
            "--ci-gate",
        ],
    )
    assert res_eval.exit_code == 0, res_eval.stdout
    assert json_out.exists()
    assert otlp_out.exists()

    # CI gate returns exit code 1 when evaluating a failing instance.
    res_fail = runner.invoke(
        app,
        [
            "evaluate",
            str(DEFAULT_MINI_REPOS_DIR / "02_rate_limiter_edge_case"),
            "--mock",
            "--sandbox",
            "local",
            "--ci-gate",
        ],
    )
    assert res_fail.exit_code == 1


@pytest.mark.docker
def test_end_to_end_mini_repos_with_live_docker_sandbox(tmp_path: Path):
    sandbox = DockerSandbox()
    if not sandbox.is_available():
        pytest.skip("Docker daemon not reachable")

    instances = load_all_mini_repos()
    llm = MockLLMClient()
    ckpt = tmp_path / "docker_run.jsonl"

    reports, comparison = run_benchmark(
        instances,
        agent_judge=AgentJudge(llm, sandbox=sandbox),
        single_judge=SinglePassJudge(llm),
        mode="both",
        checkpoint_path=ckpt,
    )
    assert len(reports) == 20
    ag = next(s for s in comparison.judges if s.judge_type == "agent_judge")
    assert ag.alignment_accuracy == 1.0
    assert ag.false_pass_rate == 0.0
    assert ag.mean_sandbox_calls >= 1.0
