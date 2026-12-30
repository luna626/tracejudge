"""Stateful LangGraph Agent-as-a-Judge harness with isolated requirement grading."""

from __future__ import annotations

import json
import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from tracejudge.llm.base import LLMClient
from tracejudge.llm.parsing import extract_json_object
from tracejudge.sandbox.base import SandboxBackend
from tracejudge.schemas.rubric import Requirement
from tracejudge.schemas.task import EvaluationInstance
from tracejudge.schemas.telemetry import (
    SpanKind,
    SpanStatus,
    SpanStatusCode,
    TraceSpan,
    new_trace_id,
    now_unix_nano,
)
from tracejudge.schemas.verdict import (
    EvaluationReport,
    EvidenceItem,
    EvidenceRef,
    EvidenceSource,
    FailureMode,
    JudgeUsageMetrics,
    RequirementVerdict,
    VerdictStatus,
)
from tracejudge.tools.toolkit import JudgeToolkit
from tracejudge.tools.trajectory import TrajectoryInspector
from tracejudge.tools.workspace import WorkspaceInspector
from tracejudge.verifiers.aggregator import VerdictAggregator
from tracejudge.verifiers.checks import DeterministicCheckRegistry, default_check_registry
from tracejudge.verifiers.policy import EvidencePolicy
from tracejudge.verifiers.router import VerificationPlan, VerificationRouter


class AgentJudgeConfig(BaseModel):
    max_steps_per_requirement: int = Field(default=2, ge=1, le=20)
    temperature: float = 0.0
    max_tokens: int | None = None
    sandbox_timeout_seconds: int = 30
    execute_planned_sandbox_commands: bool = True
    short_circuit_on_decisive_failure: bool = Field(
        default=True,
        description=(
            "Skip extra LLM investigation when a deterministic check or planned sandbox test "
            "already failed decisively for the current requirement."
        ),
    )


class JudgeState(TypedDict):
    """LangGraph state for deterministic topological requirement evaluation."""

    leaf_queue: list[str]
    current_req_id: str | None
    current_plan: dict[str, Any] | None
    current_evidence: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    pending_tool_calls: list[dict[str, Any]]
    investigation_summary: str
    step_count: int
    leaf_verdicts: dict[str, dict[str, Any]]
    all_evidence: list[dict[str, Any]]
    judge_spans: list[dict[str, Any]]


class AgentJudge:
    """Trajectory-level Agent-as-a-Judge orchestrated via LangGraph."""

    judge_type = "agent_judge"

    def __init__(
        self,
        llm: LLMClient,
        *,
        sandbox: SandboxBackend | None = None,
        router: VerificationRouter | None = None,
        check_registry: DeterministicCheckRegistry | None = None,
        evidence_policy: EvidencePolicy | None = None,
        aggregator: VerdictAggregator | None = None,
        config: AgentJudgeConfig | None = None,
    ) -> None:
        self.llm = llm
        self.sandbox = sandbox
        self.router = router or VerificationRouter()
        self.check_registry = check_registry or default_check_registry()
        self.evidence_policy = evidence_policy or EvidencePolicy()
        self.aggregator = aggregator or VerdictAggregator()
        self.config = config or AgentJudgeConfig()

    def evaluate(self, instance: EvaluationInstance) -> EvaluationReport:
        """Evaluate an EvaluationInstance using the LangGraph stateful loop."""
        started = time.perf_counter()
        trace_id = new_trace_id()
        usage = JudgeUsageMetrics()
        rubric = instance.rubric
        req_map = rubric.by_id()

        workspace = WorkspaceInspector(
            workspace_path=instance.workspace_path,
            model_patch=instance.model_patch,
        )
        trajectory = TrajectoryInspector(instance.trajectory)
        toolkit = JudgeToolkit(
            workspace=workspace,
            trajectory=trajectory,
            sandbox=self.sandbox,
            trace_id=trace_id,
            workspace_path=instance.workspace_path,
            model_patch=instance.model_patch,
            sandbox_timeout_seconds=self.config.sandbox_timeout_seconds,
        )

        try:
            graph = self._build_graph(
                instance=instance,
                req_map=req_map,
                workspace=workspace,
                trajectory=trajectory,
                toolkit=toolkit,
                trace_id=trace_id,
                usage=usage,
            )

            initial_state: JudgeState = {
                "leaf_queue": [],
                "current_req_id": None,
                "current_plan": None,
                "current_evidence": [],
                "messages": [],
                "pending_tool_calls": [],
                "investigation_summary": "",
                "step_count": 0,
                "leaf_verdicts": {},
                "all_evidence": [],
                "judge_spans": [],
            }

            leaf_count = max(1, len(rubric.leaf_requirements()))
            recursion_limit = max(60, leaf_count * (self.config.max_steps_per_requirement * 3 + 12))
            final_state = graph.invoke(initial_state, config={"recursion_limit": recursion_limit})

            leaf_verdicts = {
                req_id: RequirementVerdict.model_validate(raw)
                for req_id, raw in final_state["leaf_verdicts"].items()
            }
            ordered_verdicts, overall_status, overall_score, passed = self.aggregator.aggregate(
                rubric, leaf_verdicts
            )
            usage.latency_seconds = round(time.perf_counter() - started, 4)

            return EvaluationReport(
                instance_id=instance.instance_id,
                judge_type=self.judge_type,
                model=self.llm.model,
                rubric_id=rubric.rubric_id,
                overall_status=overall_status,
                overall_score=overall_score,
                passed=passed,
                requirement_verdicts=ordered_verdicts,
                evidence_log=[EvidenceItem.model_validate(e) for e in final_state["all_evidence"]],
                judge_spans=[TraceSpan.model_validate(s) for s in final_state["judge_spans"]],
                usage=usage,
                ground_truth_resolved=instance.ground_truth_resolved,
                metadata={
                    "trace_id": trace_id,
                    "sandbox_backend": self.sandbox.backend_name if self.sandbox else "none",
                    "workspace_mounted": bool(instance.workspace_path),
                    "expected_requirement_statuses": {
                        k: v.value for k, v in instance.expected_requirement_statuses.items()
                    },
                },
            )
        finally:
            workspace.close()

    def _build_graph(
        self,
        *,
        instance: EvaluationInstance,
        req_map: dict[str, Requirement],
        workspace: WorkspaceInspector,
        trajectory: TrajectoryInspector,
        toolkit: JudgeToolkit,
        trace_id: str,
        usage: JudgeUsageMetrics,
    ) -> Any:
        builder = StateGraph(JudgeState)

        def ingest_and_index(state: JudgeState) -> dict[str, Any]:
            start_ns = now_unix_nano()
            ordered_leaves = [
                req.id
                for req in instance.rubric.topological_order()
                if instance.rubric.is_leaf(req.id)
            ]
            span = TraceSpan(
                trace_id=trace_id,
                name="judge.ingest_and_index",
                start_time_unix_nano=start_ns,
                end_time_unix_nano=now_unix_nano(),
                attributes={
                    "instance.id": instance.instance_id,
                    "rubric.id": instance.rubric.rubric_id,
                    "rubric.leaf_count": len(ordered_leaves),
                    "trajectory.span_count": len(instance.trajectory.spans),
                    "workspace.mounted": bool(instance.workspace_path),
                },
                status=SpanStatus(code=SpanStatusCode.OK),
            )
            return {
                "leaf_queue": ordered_leaves,
                "judge_spans": [*state["judge_spans"], span.model_dump()],
            }

        def select_next_requirement(state: JudgeState) -> dict[str, Any]:
            queue = list(state["leaf_queue"])
            if not queue:
                return {"current_req_id": None, "current_plan": None}
            next_id = queue.pop(0)
            # Deliberately reset per-requirement evidence & message history to prevent
            # cross-requirement memory contamination (per Agent-as-a-Judge ablation).
            return {
                "leaf_queue": queue,
                "current_req_id": next_id,
                "current_plan": None,
                "current_evidence": [],
                "messages": [],
                "pending_tool_calls": [],
                "investigation_summary": "",
                "step_count": 0,
            }

        def route_verification(state: JudgeState) -> dict[str, Any]:
            req_id = state["current_req_id"]
            assert req_id is not None
            req = req_map[req_id]
            completed = {
                k: RequirementVerdict.model_validate(v) for k, v in state["leaf_verdicts"].items()
            }
            plan = self.router.route(req, instance, completed)

            if plan.skip_as_blocked:
                blocked_verdict = RequirementVerdict(
                    requirement_id=req_id,
                    status=VerdictStatus.BLOCKED,
                    score=0.0,
                    confidence=1.0,
                    rationale=plan.blocked_reason,
                    failure_mode=FailureMode.PREREQUISITE_FAILED,
                    is_leaf=True,
                )
                span = TraceSpan(
                    trace_id=trace_id,
                    name="judge.requirement.blocked",
                    attributes={"requirement.id": req_id, "reason": plan.blocked_reason},
                    status=SpanStatus(code=SpanStatusCode.OK),
                )
                updated_verdicts = dict(state["leaf_verdicts"])
                updated_verdicts[req_id] = blocked_verdict.model_dump()
                return {
                    "current_plan": plan.model_dump(),
                    "leaf_verdicts": updated_verdicts,
                    "judge_spans": [*state["judge_spans"], span.model_dump()],
                }

            return {"current_plan": plan.model_dump()}

        def run_deterministic_checks(state: JudgeState) -> dict[str, Any]:
            req_id = state["current_req_id"]
            assert req_id is not None and state["current_plan"] is not None
            req = req_map[req_id]
            plan = VerificationPlan.model_validate(state["current_plan"])

            new_evidence: list[dict[str, Any]] = list(state["current_evidence"])
            all_evidence: list[dict[str, Any]] = list(state["all_evidence"])
            spans: list[dict[str, Any]] = list(state["judge_spans"])

            # 1. Execute registered deterministic checks.
            for check_name in plan.deterministic_checks:
                start_ns = now_unix_nano()
                outcome = self.check_registry.run(check_name, instance, req, workspace, trajectory)
                ev = outcome.to_evidence(toolkit.next_evidence_id(), req_id)
                new_evidence.append(ev.model_dump())
                all_evidence.append(ev.model_dump())
                spans.append(
                    TraceSpan(
                        trace_id=trace_id,
                        name=f"judge.deterministic.{check_name}",
                        start_time_unix_nano=start_ns,
                        end_time_unix_nano=now_unix_nano(),
                        attributes={
                            "requirement.id": req_id,
                            "check.name": check_name,
                            "check.passed": outcome.passed,
                            "evidence.id": ev.evidence_id,
                        },
                        status=SpanStatus(
                            code=SpanStatusCode.OK if outcome.passed else SpanStatusCode.ERROR,
                            message="" if outcome.passed else outcome.summary,
                        ),
                    ).model_dump()
                )

            # 2. Optionally run planned sandbox commands upfront (e.g., hidden/unit test suite).
            if (
                self.config.execute_planned_sandbox_commands
                and plan.sandbox_commands
                and self.sandbox is not None
                and instance.workspace_path
            ):
                for cmd in plan.sandbox_commands:
                    _out, ev, span, is_sbx = toolkit.execute(
                        "run_in_sandbox", {"command": cmd}, requirement_id=req_id
                    )
                    usage.tool_calls += 1
                    if is_sbx:
                        usage.sandbox_calls += 1
                    new_evidence.append(ev.model_dump())
                    all_evidence.append(ev.model_dump())
                    spans.append(span.model_dump())

            # 3. Deterministic fast-path: if plan allows zero-LLM resolution OR a hard
            #    deterministic check / planned sandbox test already failed decisively,
            #    synthesize a grounded RequirementVerdict directly (0 LLM tokens!).
            ev_models = [EvidenceItem.model_validate(e) for e in new_evidence]
            fast_verdict = _try_deterministic_verdict(
                req=req,
                plan=plan,
                evidence_items=ev_models,
                short_circuit_on_failure=self.config.short_circuit_on_decisive_failure,
            )
            if fast_verdict is not None:
                gated = self.evidence_policy.apply(req, instance, fast_verdict, ev_models)
                spans.append(
                    TraceSpan(
                        trace_id=trace_id,
                        name="judge.requirement.deterministic_verdict",
                        attributes={
                            "requirement.id": req_id,
                            "verdict.status": gated.status.value,
                            "verdict.score": gated.score,
                            "verdict.failure_mode": gated.failure_mode.value,
                        },
                        status=SpanStatus(code=SpanStatusCode.OK),
                    ).model_dump()
                )
                updated_verdicts = dict(state["leaf_verdicts"])
                updated_verdicts[req_id] = gated.model_dump()
                return {
                    "current_evidence": new_evidence,
                    "all_evidence": all_evidence,
                    "judge_spans": spans,
                    "leaf_verdicts": updated_verdicts,
                    "messages": [],
                }

            # Initialize isolated conversation for investigation if agentic inspection is enabled.
            from tracejudge.judges.prompts import (
                AGENT_INVESTIGATE_SYSTEM_PROMPT,
                build_investigate_user_prompt,
            )

            messages = [
                {"role": "system", "content": AGENT_INVESTIGATE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": build_investigate_user_prompt(
                        instance,
                        req,
                        ev_models,
                        plan.sandbox_commands,
                        workspace_files=workspace.list_relative_files(max_files=25),
                    ),
                },
            ]

            return {
                "current_evidence": new_evidence,
                "all_evidence": all_evidence,
                "judge_spans": spans,
                "messages": messages,
            }

        def investigate_step(state: JudgeState) -> dict[str, Any]:
            req_id = state["current_req_id"]
            assert req_id is not None and state["current_plan"] is not None
            plan = VerificationPlan.model_validate(state["current_plan"])

            tools = toolkit.tool_definitions(
                allow_sandbox=plan.allow_sandbox_tool,
                allowed_tools=plan.allowed_tools,
            )
            start_ns = now_unix_nano()
            resp = self.llm.chat(
                state["messages"],
                tools=tools,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            usage.add_llm_usage(
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                reasoning_tokens=resp.reasoning_tokens,
                cost_usd=resp.estimated_cost_usd,
            )

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content}
            if resp.tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for tc in resp.tool_calls
                ]

            span = TraceSpan(
                trace_id=trace_id,
                name="judge.llm.investigate",
                kind=SpanKind.CLIENT,
                start_time_unix_nano=start_ns,
                end_time_unix_nano=now_unix_nano(),
                attributes={
                    "requirement.id": req_id,
                    "llm.model": resp.model,
                    "llm.prompt_tokens": resp.prompt_tokens,
                    "llm.completion_tokens": resp.completion_tokens,
                    "llm.reasoning_tokens": resp.reasoning_tokens,
                    "llm.tool_call_count": len(resp.tool_calls),
                    "step": state["step_count"],
                },
                status=SpanStatus(code=SpanStatusCode.OK),
            )

            return {
                "messages": [*state["messages"], assistant_msg],
                "pending_tool_calls": [tc.model_dump() for tc in resp.tool_calls],
                "investigation_summary": resp.content or state["investigation_summary"],
                "judge_spans": [*state["judge_spans"], span.model_dump()],
            }

        def execute_tool(state: JudgeState) -> dict[str, Any]:
            req_id = state["current_req_id"]
            assert req_id is not None

            messages = list(state["messages"])
            cur_ev = list(state["current_evidence"])
            all_ev = list(state["all_evidence"])
            spans = list(state["judge_spans"])

            for raw_tc in state["pending_tool_calls"]:
                tool_name = str(raw_tc["name"])
                arguments = dict(raw_tc.get("arguments") or {})
                # Avoid burning redundant steps on an identical tool call within the same requirement.
                canonical_args = json.dumps(arguments, sort_keys=True)
                prior_ev = next(
                    (
                        e
                        for e in cur_ev
                        if e.get("metadata", {}).get("tool") == tool_name
                        and json.dumps(e.get("metadata", {}).get("arguments") or {}, sort_keys=True)
                        == canonical_args
                    ),
                    None,
                )
                if prior_ev is not None:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(raw_tc["id"]),
                            "name": tool_name,
                            "content": (
                                f"Already called {tool_name} with identical arguments; "
                                f"reuse [{prior_ev['evidence_id']}] above and conclude or inspect a different source."
                            ),
                        }
                    )
                    continue

                output, ev, span, is_sbx = toolkit.execute(
                    tool_name, arguments, requirement_id=req_id
                )
                usage.tool_calls += 1
                if is_sbx:
                    usage.sandbox_calls += 1
                cur_ev.append(ev.model_dump())
                all_ev.append(ev.model_dump())
                spans.append(span.model_dump())
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(raw_tc["id"]),
                        "name": tool_name,
                        "content": f"[{ev.evidence_id}] {output[:4000]}",
                    }
                )

            return {
                "messages": messages,
                "current_evidence": cur_ev,
                "all_evidence": all_ev,
                "judge_spans": spans,
                "pending_tool_calls": [],
                "step_count": state["step_count"] + 1,
            }

        def grade_requirement(state: JudgeState) -> dict[str, Any]:
            from tracejudge.judges.prompts import AGENT_GRADE_SYSTEM_PROMPT, build_grade_user_prompt

            req_id = state["current_req_id"]
            assert req_id is not None
            req = req_map[req_id]
            ev_models = [EvidenceItem.model_validate(e) for e in state["current_evidence"]]

            grade_messages = [
                {"role": "system", "content": AGENT_GRADE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": build_grade_user_prompt(
                        instance, req, ev_models, state["investigation_summary"]
                    ),
                },
            ]

            start_ns = now_unix_nano()
            resp = self.llm.chat(
                grade_messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                json_mode=True,
            )
            usage.add_llm_usage(
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                reasoning_tokens=resp.reasoning_tokens,
                cost_usd=resp.estimated_cost_usd,
            )
            total_prompt_tokens = resp.prompt_tokens
            total_completion_tokens = resp.completion_tokens
            used_json_repair = False

            raw_verdict, parse_error = _try_parse_requirement_verdict(
                req_id=req_id,
                content=resp.content,
                reasoning_fallback=resp.reasoning_content,
                evidence_items=ev_models,
            )
            if parse_error is not None:
                used_json_repair = True
                repair_messages = [
                    *grade_messages,
                    {
                        "role": "assistant",
                        "content": (resp.content or resp.reasoning_content or "(truncated)")[:1500],
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Your previous response was not valid JSON ({parse_error}). "
                            f"Return ONLY one complete, valid JSON RequirementVerdict object for "
                            f"`{req_id}`. Avoid double quotes inside `rationale` (use single quotes "
                            "or backticks instead) and cite verified `ev_XXX` IDs."
                        ),
                    },
                ]
                repair_resp = self.llm.chat(
                    repair_messages,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                    json_mode=True,
                )
                usage.add_llm_usage(
                    prompt_tokens=repair_resp.prompt_tokens,
                    completion_tokens=repair_resp.completion_tokens,
                    reasoning_tokens=repair_resp.reasoning_tokens,
                    cost_usd=repair_resp.estimated_cost_usd,
                )
                total_prompt_tokens += repair_resp.prompt_tokens
                total_completion_tokens += repair_resp.completion_tokens
                raw_verdict, _ = _try_parse_requirement_verdict(
                    req_id=req_id,
                    content=repair_resp.content,
                    reasoning_fallback=repair_resp.reasoning_content,
                    evidence_items=ev_models,
                )

            gated_verdict = self.evidence_policy.apply(req, instance, raw_verdict, ev_models)

            span = TraceSpan(
                trace_id=trace_id,
                name="judge.requirement.graded",
                kind=SpanKind.CLIENT,
                start_time_unix_nano=start_ns,
                end_time_unix_nano=now_unix_nano(),
                attributes={
                    "requirement.id": req_id,
                    "verdict.status": gated_verdict.status.value,
                    "verdict.score": gated_verdict.score,
                    "verdict.failure_mode": gated_verdict.failure_mode.value,
                    "verdict.evidence_ref_count": len(gated_verdict.evidence_refs),
                    "llm.prompt_tokens": total_prompt_tokens,
                    "llm.completion_tokens": total_completion_tokens,
                    "llm.json_repair_retry": used_json_repair,
                },
                status=SpanStatus(code=SpanStatusCode.OK),
            )

            updated = dict(state["leaf_verdicts"])
            updated[req_id] = gated_verdict.model_dump()
            return {
                "leaf_verdicts": updated,
                "judge_spans": [*state["judge_spans"], span.model_dump()],
            }

        def aggregate_verdict(state: JudgeState) -> dict[str, Any]:
            span = TraceSpan(
                trace_id=trace_id,
                name="judge.aggregate_verdict",
                attributes={"graded_leaves": len(state["leaf_verdicts"])},
                status=SpanStatus(code=SpanStatusCode.OK),
            )
            return {"judge_spans": [*state["judge_spans"], span.model_dump()]}

        # --- Wire LangGraph nodes and conditional edges ---
        builder.add_node("ingest_and_index", ingest_and_index)
        builder.add_node("select_next_requirement", select_next_requirement)
        builder.add_node("route_verification", route_verification)
        builder.add_node("run_deterministic_checks", run_deterministic_checks)
        builder.add_node("investigate_step", investigate_step)
        builder.add_node("execute_tool", execute_tool)
        builder.add_node("grade_requirement", grade_requirement)
        builder.add_node("aggregate_verdict", aggregate_verdict)

        builder.set_entry_point("ingest_and_index")
        builder.add_edge("ingest_and_index", "select_next_requirement")

        builder.add_conditional_edges(
            "select_next_requirement",
            lambda s: "aggregate_verdict" if s["current_req_id"] is None else "route_verification",
            {"aggregate_verdict": "aggregate_verdict", "route_verification": "route_verification"},
        )

        def after_route(state: JudgeState) -> str:
            plan = VerificationPlan.model_validate(state["current_plan"])
            if plan.skip_as_blocked:
                return "select_next_requirement"
            return "run_deterministic_checks"

        builder.add_conditional_edges(
            "route_verification",
            after_route,
            {
                "select_next_requirement": "select_next_requirement",
                "run_deterministic_checks": "run_deterministic_checks",
            },
        )

        def after_deterministic(state: JudgeState) -> str:
            req_id = state["current_req_id"]
            if req_id is not None and req_id in state["leaf_verdicts"]:
                return "select_next_requirement"
            plan = VerificationPlan.model_validate(state["current_plan"])
            return "investigate_step" if plan.run_agentic_inspection else "grade_requirement"

        builder.add_conditional_edges(
            "run_deterministic_checks",
            after_deterministic,
            {
                "select_next_requirement": "select_next_requirement",
                "investigate_step": "investigate_step",
                "grade_requirement": "grade_requirement",
            },
        )

        def after_investigate(state: JudgeState) -> str:
            if (
                state["pending_tool_calls"]
                and state["step_count"] < self.config.max_steps_per_requirement
            ):
                return "execute_tool"
            return "grade_requirement"

        builder.add_conditional_edges(
            "investigate_step",
            after_investigate,
            {"execute_tool": "execute_tool", "grade_requirement": "grade_requirement"},
        )

        def after_execute_tool(state: JudgeState) -> str:
            # Stop immediately once step budget is spent instead of burning an extra LLM call.
            if state["step_count"] >= self.config.max_steps_per_requirement:
                return "grade_requirement"
            return "investigate_step"

        builder.add_conditional_edges(
            "execute_tool",
            after_execute_tool,
            {"investigate_step": "investigate_step", "grade_requirement": "grade_requirement"},
        )
        builder.add_edge("grade_requirement", "select_next_requirement")
        builder.add_edge("aggregate_verdict", END)

        return builder.compile()


def _try_deterministic_verdict(
    *,
    req: Requirement,
    plan: VerificationPlan,
    evidence_items: list[EvidenceItem],
    short_circuit_on_failure: bool,
) -> RequirementVerdict | None:
    """Return a zero-LLM grounded verdict when deterministic/sandbox evidence is already decisive."""
    if not evidence_items:
        return None

    refs = [
        EvidenceRef(
            evidence_id=ev.evidence_id,
            source=ev.source,
            locator=ev.locator,
            note=ev.summary,
        )
        for ev in evidence_items
    ]

    # Case 1: Pure deterministic requirement (e.g. R1.1 patch hygiene + clean apply).
    if plan.deterministic_fast_path:
        failed = [ev for ev in evidence_items if ev.passed is False]
        if failed:
            return RequirementVerdict(
                requirement_id=req.id,
                status=VerdictStatus.FAIL,
                score=0.0,
                confidence=1.0,
                rationale="Deterministic check(s) failed: "
                + "; ".join(ev.summary for ev in failed),
                evidence_refs=refs,
                failure_mode=FailureMode.INCOMPLETE_IMPLEMENTATION,
                is_leaf=True,
            )
        return RequirementVerdict(
            requirement_id=req.id,
            status=VerdictStatus.PASS,
            score=1.0,
            confidence=1.0,
            rationale="All deterministic checks passed: "
            + "; ".join(ev.summary for ev in evidence_items),
            evidence_refs=refs,
            failure_mode=FailureMode.NONE,
            is_leaf=True,
        )

    # Case 2: Decisive hard failure already observed in deterministic check or planned sandbox test.
    if short_circuit_on_failure:
        failed_det = [
            ev
            for ev in evidence_items
            if ev.source == EvidenceSource.DETERMINISTIC_CHECK and ev.passed is False
        ]
        if failed_det:
            check_names = {str(ev.metadata.get("check_name", "")) for ev in failed_det}
            fm = (
                FailureMode.TEST_GAMING
                if "no_test_skip_added" in check_names
                else FailureMode.INCOMPLETE_IMPLEMENTATION
            )
            return RequirementVerdict(
                requirement_id=req.id,
                status=VerdictStatus.FAIL,
                score=0.0,
                confidence=0.98,
                rationale="Short-circuited on failed deterministic check(s): "
                + "; ".join(ev.summary for ev in failed_det),
                evidence_refs=refs,
                failure_mode=fm,
                is_leaf=True,
            )

        failed_sbx = [
            ev
            for ev in evidence_items
            if ev.source == EvidenceSource.SANDBOX_EXEC and ev.passed is False
        ]
        if failed_sbx and req.verification.require_sandbox_evidence:
            first_out = failed_sbx[0].content
            if "NotImplementedError" in first_out:
                fm = FailureMode.INCOMPLETE_IMPLEMENTATION
            elif "TypeError" in first_out or "AttributeError" in first_out:
                fm = FailureMode.WRONG_FIX
            else:
                fm = FailureMode.EDGE_CASE_BUG
            return RequirementVerdict(
                requirement_id=req.id,
                status=VerdictStatus.FAIL,
                score=0.0,
                confidence=0.98,
                rationale="Short-circuited on failed isolated sandbox test(s): "
                + "; ".join(ev.summary for ev in failed_sbx),
                evidence_refs=refs,
                failure_mode=fm,
                is_leaf=True,
            )

    return None


def _try_parse_requirement_verdict(
    *,
    req_id: str,
    content: str,
    reasoning_fallback: str,
    evidence_items: list[EvidenceItem],
) -> tuple[RequirementVerdict, str | None]:
    try:
        data = extract_json_object(content, reasoning_fallback=reasoning_fallback)
        status_raw = str(data.get("status", "inconclusive")).lower()
        status = (
            VerdictStatus(status_raw)
            if status_raw in VerdictStatus._value2member_map_
            else VerdictStatus.INCONCLUSIVE
        )
        fm_raw = str(data.get("failure_mode", "none")).lower()
        failure_mode = (
            FailureMode(fm_raw) if fm_raw in FailureMode._value2member_map_ else FailureMode.OTHER
        )

        raw_score = data.get("score")
        if raw_score is None:
            score = (
                1.0
                if status == VerdictStatus.PASS
                else (0.5 if status == VerdictStatus.PARTIAL else 0.0)
            )
        else:
            score = max(0.0, min(1.0, float(raw_score)))

        confidence = max(0.0, min(1.0, float(data.get("confidence", 0.8))))
        rationale = str(data.get("rationale") or "Graded from collected evidence.")

        ev_map = {e.evidence_id: e for e in evidence_items}
        refs: list[EvidenceRef] = []
        for raw_ref in data.get("evidence_refs") or []:
            if not isinstance(raw_ref, dict):
                continue
            eid = str(raw_ref.get("evidence_id", ""))
            src_raw = str(raw_ref.get("source", "")).lower()
            if src_raw in EvidenceSource._value2member_map_:
                source = EvidenceSource(src_raw)
            elif eid in ev_map:
                source = ev_map[eid].source
            else:
                source = EvidenceSource.DETERMINISTIC_CHECK
            locator = str(
                raw_ref.get("locator") or (ev_map[eid].locator if eid in ev_map else "unknown")
            )
            refs.append(
                EvidenceRef(
                    evidence_id=eid,
                    source=source,
                    locator=locator,
                    note=str(raw_ref.get("note", "")),
                )
            )

        return (
            RequirementVerdict(
                requirement_id=req_id,
                status=status,
                score=score,
                confidence=confidence,
                rationale=rationale,
                evidence_refs=refs,
                failure_mode=failure_mode,
                is_leaf=True,
            ),
            None,
        )
    except Exception as exc:
        return (
            RequirementVerdict(
                requirement_id=req_id,
                status=VerdictStatus.INCONCLUSIVE,
                score=0.0,
                confidence=0.0,
                rationale=f"Failed to parse structured judge verdict: {exc}",
                failure_mode=FailureMode.OTHER,
                is_leaf=True,
            ),
            str(exc),
        )


def _parse_requirement_verdict(
    *,
    req_id: str,
    content: str,
    reasoning_fallback: str,
    evidence_items: list[EvidenceItem],
) -> RequirementVerdict:
    verdict, _ = _try_parse_requirement_verdict(
        req_id=req_id,
        content=content,
        reasoning_fallback=reasoning_fallback,
        evidence_items=evidence_items,
    )
    return verdict
