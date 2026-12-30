"""Fair Single-Pass LLM-as-a-Judge baselines (static and execution-augmented)."""

from __future__ import annotations

import time

from tracejudge.judges.prompts import SINGLE_PASS_SYSTEM_PROMPT, build_single_pass_user_prompt
from tracejudge.llm.base import LLMClient
from tracejudge.llm.parsing import extract_json_object
from tracejudge.sandbox.base import SandboxBackend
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
    EvidenceSource,
    FailureMode,
    JudgeUsageMetrics,
    RequirementVerdict,
    VerdictStatus,
)
from tracejudge.tools.trajectory import TrajectoryInspector
from tracejudge.tools.workspace import WorkspaceInspector
from tracejudge.verifiers.aggregator import VerdictAggregator
from tracejudge.verifiers.checks import DeterministicCheckRegistry, default_check_registry
from tracejudge.verifiers.policy import EvidencePolicy
from tracejudge.verifiers.router import VerificationRouter


class SinglePassJudge:
    """Single-pass static LLM-as-a-Judge baseline for apples-to-apples comparisons."""

    judge_type = "single_pass_judge"

    def __init__(
        self,
        llm: LLMClient,
        *,
        aggregator: VerdictAggregator | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        max_diff_chars: int = 12_000,
        max_trace_chars: int = 8_000,
    ) -> None:
        self.llm = llm
        self.aggregator = aggregator or VerdictAggregator()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_diff_chars = max_diff_chars
        self.max_trace_chars = max_trace_chars

    def evaluate(self, instance: EvaluationInstance) -> EvaluationReport:
        return self._evaluate_with_evidence(instance, precollected_evidence=[], extra_spans=[])

    def _evaluate_with_evidence(
        self,
        instance: EvaluationInstance,
        *,
        precollected_evidence: list[EvidenceItem],
        extra_spans: list[TraceSpan],
        usage: JudgeUsageMetrics | None = None,
        started: float | None = None,
        trace_id: str | None = None,
        extra_metadata: dict[str, object] | None = None,
        evidence_policy: EvidencePolicy | None = None,
        evidence_by_req: dict[str, list[EvidenceItem]] | None = None,
    ) -> EvaluationReport:
        started = started if started is not None else time.perf_counter()
        trace_id = trace_id or new_trace_id()
        usage = usage or JudgeUsageMetrics()
        rubric = instance.rubric

        messages = [
            {"role": "system", "content": SINGLE_PASS_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_single_pass_user_prompt(
                    instance,
                    rubric,
                    max_diff_chars=self.max_diff_chars,
                    max_trace_chars=self.max_trace_chars,
                    precollected_evidence=precollected_evidence or None,
                ),
            },
        ]

        start_ns = now_unix_nano()
        resp = self.llm.chat(
            messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            json_mode=True,
        )
        end_ns = now_unix_nano()

        usage.add_llm_usage(
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            reasoning_tokens=resp.reasoning_tokens,
            cost_usd=resp.estimated_cost_usd,
        )
        total_prompt_tokens = resp.prompt_tokens
        total_completion_tokens = resp.completion_tokens
        total_reasoning_tokens = resp.reasoning_tokens
        used_json_repair = False

        leaf_verdicts, parse_error = self._try_parse_leaf_verdicts(
            instance, resp.content, resp.reasoning_content
        )

        # If model returned broken/truncated JSON or an unrecognized wrapper with no leaves, run 1 repair retry.
        if parse_error is not None or not leaf_verdicts:
            used_json_repair = True
            leaf_ids = [req.id for req in rubric.leaf_requirements()]
            issue_hint = (
                f"was not valid JSON ({parse_error})"
                if parse_error is not None
                else "did not match the required `requirement_verdicts` list"
            )
            repair_messages = [
                *messages,
                {
                    "role": "assistant",
                    "content": (resp.content or resp.reasoning_content or "(truncated)")[:1500],
                },
                {
                    "role": "user",
                    "content": (
                        f"Your previous response {issue_hint}. "
                        f'Return ONLY one complete, valid JSON object `{{"requirement_verdicts": [...]}}` '
                        f"containing one object for EACH exact requirement_id in {leaf_ids}. "
                        "Avoid double quotes inside `rationale` (use single quotes or backticks instead)."
                    ),
                },
            ]
            repair_resp = self.llm.chat(
                repair_messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                json_mode=True,
            )
            end_ns = now_unix_nano()
            usage.add_llm_usage(
                prompt_tokens=repair_resp.prompt_tokens,
                completion_tokens=repair_resp.completion_tokens,
                reasoning_tokens=repair_resp.reasoning_tokens,
                cost_usd=repair_resp.estimated_cost_usd,
            )
            total_prompt_tokens += repair_resp.prompt_tokens
            total_completion_tokens += repair_resp.completion_tokens
            total_reasoning_tokens += repair_resp.reasoning_tokens
            leaf_verdicts, _ = self._try_parse_leaf_verdicts(
                instance, repair_resp.content, repair_resp.reasoning_content
            )

        if evidence_policy is not None:
            req_map = rubric.by_id()
            for req_id, verdict in list(leaf_verdicts.items()):
                req = req_map.get(req_id)
                if req is None:
                    continue
                req_ev = (
                    evidence_by_req.get(req_id, [])
                    if evidence_by_req is not None
                    else [ev for ev in precollected_evidence if ev.requirement_id == req_id]
                )
                leaf_verdicts[req_id] = evidence_policy.apply(req, instance, verdict, req_ev)

        ordered_verdicts, overall_status, overall_score, passed = self.aggregator.aggregate(
            rubric, leaf_verdicts
        )
        usage.latency_seconds = round(time.perf_counter() - started, 4)

        span = TraceSpan(
            trace_id=trace_id,
            name=f"{self.judge_type}.evaluate",
            kind=SpanKind.CLIENT,
            start_time_unix_nano=start_ns,
            end_time_unix_nano=end_ns,
            attributes={
                "instance.id": instance.instance_id,
                "llm.model": resp.model,
                "llm.prompt_tokens": total_prompt_tokens,
                "llm.completion_tokens": total_completion_tokens,
                "llm.reasoning_tokens": total_reasoning_tokens,
                "llm.json_repair_retry": used_json_repair,
                "evidence.precollected_count": len(precollected_evidence),
                "overall.status": overall_status.value,
                "overall.score": overall_score,
            },
            status=SpanStatus(code=SpanStatusCode.OK),
        )

        meta: dict[str, object] = {
            "trace_id": trace_id,
            "expected_requirement_statuses": {
                k: v.value for k, v in instance.expected_requirement_statuses.items()
            },
        }
        if extra_metadata:
            meta.update(extra_metadata)

        return EvaluationReport(
            instance_id=instance.instance_id,
            judge_type=self.judge_type,
            model=self.llm.model,
            rubric_id=rubric.rubric_id,
            overall_status=overall_status,
            overall_score=overall_score,
            passed=passed,
            requirement_verdicts=ordered_verdicts,
            evidence_log=precollected_evidence,
            judge_spans=[*extra_spans, span],
            usage=usage,
            ground_truth_resolved=instance.ground_truth_resolved,
            metadata=meta,
        )

    def _try_parse_leaf_verdicts(
        self,
        instance: EvaluationInstance,
        content: str,
        reasoning_fallback: str,
    ) -> tuple[dict[str, RequirementVerdict], str | None]:
        leaf_ids = [req.id for req in instance.rubric.leaf_requirements()]
        leaf_lookup = {lid.lower(): lid for lid in leaf_ids}
        parsed_map: dict[str, RequirementVerdict] = {}

        try:
            payload = extract_json_object(content, reasoning_fallback=reasoning_fallback)
            items = _extract_verdict_items(payload, leaf_lookup)
            for req_id, item in items:
                status_raw = str(item.get("status", "inconclusive")).lower().strip()
                status = (
                    VerdictStatus(status_raw)
                    if status_raw in VerdictStatus._value2member_map_
                    else VerdictStatus.INCONCLUSIVE
                )
                fm_raw = str(item.get("failure_mode", "none")).lower().strip()
                fm = (
                    FailureMode(fm_raw)
                    if fm_raw in FailureMode._value2member_map_
                    else FailureMode.OTHER
                )
                raw_score = item.get("score")
                score = (
                    max(0.0, min(1.0, float(raw_score)))
                    if raw_score is not None
                    else (1.0 if status == VerdictStatus.PASS else 0.0)
                )
                parsed_map[req_id] = RequirementVerdict(
                    requirement_id=req_id,
                    status=status,
                    score=score,
                    confidence=max(0.0, min(1.0, float(item.get("confidence", 0.75)))),
                    rationale=str(item.get("rationale") or "Graded in single pass."),
                    failure_mode=fm,
                    is_leaf=True,
                )
            return parsed_map, None
        except Exception as exc:
            for req_id in leaf_ids:
                parsed_map[req_id] = RequirementVerdict(
                    requirement_id=req_id,
                    status=VerdictStatus.INCONCLUSIVE,
                    score=0.0,
                    confidence=0.0,
                    rationale=f"Failed to parse single-pass verdict JSON: {exc}",
                    failure_mode=FailureMode.OTHER,
                    is_leaf=True,
                )
            return parsed_map, str(exc)

    def _parse_leaf_verdicts(
        self,
        instance: EvaluationInstance,
        content: str,
        reasoning_fallback: str,
    ) -> dict[str, RequirementVerdict]:
        parsed_map, _ = self._try_parse_leaf_verdicts(instance, content, reasoning_fallback)
        return parsed_map


class SinglePassExecJudge(SinglePassJudge):
    """Execution-augmented Single-Pass baseline.

    Runs the exact same upfront deterministic checks and isolated Docker sandbox commands
    scheduled by VerificationRouter as AgentJudge, injects that grounded evidence into a
    SINGLE LLM grading pass, and aggregates verdicts via the identical VerdictAggregator.
    This isolates the value of the multi-step LangGraph agent loop from sandbox execution.
    """

    judge_type = "single_pass_exec_judge"

    def __init__(
        self,
        llm: LLMClient,
        *,
        sandbox: SandboxBackend | None = None,
        router: VerificationRouter | None = None,
        check_registry: DeterministicCheckRegistry | None = None,
        evidence_policy: EvidencePolicy | None = None,
        aggregator: VerdictAggregator | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        max_diff_chars: int = 12_000,
        max_trace_chars: int = 8_000,
        sandbox_timeout_seconds: int = 30,
    ) -> None:
        super().__init__(
            llm,
            aggregator=aggregator,
            temperature=temperature,
            max_tokens=max_tokens,
            max_diff_chars=max_diff_chars,
            max_trace_chars=max_trace_chars,
        )
        self.sandbox = sandbox
        self.router = router or VerificationRouter()
        self.check_registry = check_registry or default_check_registry()
        # Enforce deterministic check & sandbox gating symmetrically with AgentJudge
        # (citations are not requested in the single-pass output schema).
        self.evidence_policy = evidence_policy or EvidencePolicy(
            enforce_valid_citations=False,
            require_citations_for_pass=False,
            enforce_deterministic_pass=True,
            enforce_sandbox_evidence=True,
            enforce_trajectory_evidence=False,
        )
        self.sandbox_timeout_seconds = sandbox_timeout_seconds

    def evaluate(self, instance: EvaluationInstance) -> EvaluationReport:
        started = time.perf_counter()
        trace_id = new_trace_id()
        usage = JudgeUsageMetrics()
        evidence_items: list[EvidenceItem] = []
        evidence_by_req: dict[str, list[EvidenceItem]] = {}
        spans: list[TraceSpan] = []

        workspace = WorkspaceInspector(
            workspace_path=instance.workspace_path,
            model_patch=instance.model_patch,
        )
        trajectory = TrajectoryInspector(instance.trajectory)

        try:
            ev_counter = 0
            seen_checks: set[tuple[str, str]] = set()
            sandbox_ev_by_cmd: dict[str, EvidenceItem] = {}

            for req in instance.rubric.topological_order():
                if not instance.rubric.is_leaf(req.id):
                    continue
                plan = self.router.route(req, instance, {})

                for check_name in plan.deterministic_checks:
                    if (req.id, check_name) in seen_checks:
                        continue
                    seen_checks.add((req.id, check_name))
                    start_ns = now_unix_nano()
                    outcome = self.check_registry.run(
                        check_name, instance, req, workspace, trajectory
                    )
                    ev_counter += 1
                    ev = outcome.to_evidence(f"ev_{ev_counter:03d}", req.id)
                    evidence_items.append(ev)
                    evidence_by_req.setdefault(req.id, []).append(ev)
                    spans.append(
                        TraceSpan(
                            trace_id=trace_id,
                            name=f"single_pass_exec.deterministic.{check_name}",
                            start_time_unix_nano=start_ns,
                            end_time_unix_nano=now_unix_nano(),
                            attributes={
                                "requirement.id": req.id,
                                "check.name": check_name,
                                "check.passed": outcome.passed,
                                "evidence.id": ev.evidence_id,
                            },
                            status=SpanStatus(
                                code=SpanStatusCode.OK if outcome.passed else SpanStatusCode.ERROR
                            ),
                        )
                    )

                if self.sandbox is not None and instance.workspace_path:
                    for cmd in plan.sandbox_commands:
                        if cmd in sandbox_ev_by_cmd:
                            evidence_by_req.setdefault(req.id, []).append(sandbox_ev_by_cmd[cmd])
                            continue
                        start_ns = now_unix_nano()
                        res = self.sandbox.run(
                            cmd,
                            workspace_path=instance.workspace_path,
                            patch=instance.model_patch,
                            timeout_seconds=self.sandbox_timeout_seconds,
                        )
                        usage.tool_calls += 1
                        usage.sandbox_calls += 1
                        ev_counter += 1
                        output = (
                            f"Sandbox ({res.backend}) command: {res.command}\n"
                            f"exit_code={res.exit_code} timed_out={res.timed_out} passed={res.passed}\n"
                            f"{res.combined_output()}"
                        )
                        ev = EvidenceItem(
                            evidence_id=f"ev_{ev_counter:03d}",
                            requirement_id=req.id,
                            source=EvidenceSource.SANDBOX_EXEC,
                            locator=f"sandbox:{cmd}",
                            summary=f"Sandbox run '{cmd}' -> passed={res.passed}",
                            content=output[:4000],
                            passed=res.passed,
                            metadata={
                                "exit_code": res.exit_code,
                                "timed_out": res.timed_out,
                                "backend": res.backend,
                            },
                        )
                        sandbox_ev_by_cmd[cmd] = ev
                        evidence_items.append(ev)
                        evidence_by_req.setdefault(req.id, []).append(ev)
                        spans.append(
                            TraceSpan(
                                trace_id=trace_id,
                                name="single_pass_exec.sandbox",
                                kind=SpanKind.CLIENT,
                                start_time_unix_nano=start_ns,
                                end_time_unix_nano=now_unix_nano(),
                                attributes={
                                    "requirement.id": req.id,
                                    "sandbox.command": cmd,
                                    "evidence.passed": res.passed,
                                    "evidence.id": ev.evidence_id,
                                },
                                status=SpanStatus(
                                    code=SpanStatusCode.OK if res.passed else SpanStatusCode.ERROR
                                ),
                            )
                        )

            return self._evaluate_with_evidence(
                instance,
                precollected_evidence=evidence_items,
                extra_spans=spans,
                usage=usage,
                started=started,
                trace_id=trace_id,
                extra_metadata={
                    "sandbox_backend": self.sandbox.backend_name if self.sandbox else "none",
                    "workspace_mounted": bool(instance.workspace_path),
                },
                evidence_policy=self.evidence_policy,
                evidence_by_req=evidence_by_req,
            )
        finally:
            workspace.close()


def _extract_verdict_items(
    payload: dict[str, object],
    leaf_lookup: dict[str, str],
) -> list[tuple[str, dict[str, object]]]:
    """Extract `(canonical_req_id, verdict_dict)` pairs from valid JSON schema variants."""
    results: list[tuple[str, dict[str, object]]] = []

    def _match_leaf_id(raw_id: str) -> str | None:
        cleaned = raw_id.strip()
        if cleaned.lower() in leaf_lookup:
            return leaf_lookup[cleaned.lower()]
        # Handle prefixes like "R1.1: Patch Hygiene" or "R1.1 - Patch Hygiene".
        token = cleaned.split(":", 1)[0].split(" ", 1)[0].strip().lower()
        return leaf_lookup.get(token)

    # 1. List container under standard or equivalent wrapper key.
    raw_list = None
    for key in ("requirement_verdicts", "verdicts", "requirements", "results"):
        val = payload.get(key)
        if isinstance(val, list):
            raw_list = val
            break
    if raw_list is not None:
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            raw_id = str(item.get("requirement_id") or item.get("id") or "")
            matched = _match_leaf_id(raw_id)
            if matched is not None:
                results.append((matched, item))
        return results

    # 2. Dict keyed directly by requirement ID (e.g. {"R1.1": {...}, "R1.2": {...}}).
    container: dict[str, object] = payload
    for key in ("requirement_verdicts", "verdicts", "requirements"):
        val = payload.get(key)
        if isinstance(val, dict):
            container = val
            break
    for k, v in container.items():
        if not isinstance(v, dict):
            continue
        matched = _match_leaf_id(str(k))
        if matched is not None:
            results.append((matched, v))
    return results
