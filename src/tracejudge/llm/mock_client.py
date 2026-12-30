"""Deterministic zero-cost mock LLM backend for CI, unit tests, and offline demos."""

from __future__ import annotations

import json
import re
from typing import Any

from tracejudge.llm.base import LLMResponse, LLMToolCall


class MockLLMClient:
    """Evidence-aware deterministic mock LLM for both AgentJudge and SinglePassJudge."""

    def __init__(self, model: str = "mock/deterministic-judge-v1") -> None:
        self.model = model
        self.call_count = 0

    def list_models(self) -> list[str]:
        return [self.model]

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.call_count += 1
        prompt_tokens = sum(len(str(m.get("content", ""))) // 4 + 4 for m in messages)

        # Single-pass judge prompt path (grades all requirements in one shot without tools).
        system_text = "\n".join(
            str(m.get("content", "")) for m in messages if m.get("role") == "system"
        )
        user_text = "\n".join(
            str(m.get("content", "")) for m in messages if m.get("role") == "user"
        )

        if "SINGLE_PASS_BASELINE" in system_text:
            payload = self._grade_single_pass(user_text)
            content = json.dumps(payload, indent=2)
            return LLMResponse(
                content=content,
                reasoning_content="Mock single-pass evaluation from static diff and trace summary.",
                prompt_tokens=prompt_tokens,
                completion_tokens=len(content) // 4 + 8,
                model=self.model,
                latency_seconds=0.015,
            )

        # AgentJudge investigation loop (tool calls allowed).
        if tools:
            next_call = self._choose_next_tool_call(messages, tools)
            if next_call is not None:
                return LLMResponse(
                    content="",
                    reasoning_content=f"Collecting targeted evidence via {next_call.name}.",
                    tool_calls=[next_call],
                    prompt_tokens=prompt_tokens,
                    completion_tokens=24,
                    model=self.model,
                    finish_reason="tool_calls",
                    latency_seconds=0.008,
                )
            return LLMResponse(
                content="Sufficient evidence collected to grade this requirement.",
                reasoning_content="All relevant inspection/sandbox channels have been queried.",
                tool_calls=[],
                prompt_tokens=prompt_tokens,
                completion_tokens=16,
                model=self.model,
                latency_seconds=0.008,
            )

        # AgentJudge structured requirement grading step.
        verdict = self._grade_requirement_from_evidence(user_text)
        content = json.dumps(verdict, indent=2)
        return LLMResponse(
            content=content,
            reasoning_content="Synthesized requirement verdict strictly from collected evidence items.",
            prompt_tokens=prompt_tokens,
            completion_tokens=len(content) // 4 + 8,
            model=self.model,
            latency_seconds=0.01,
        )

    def _choose_next_tool_call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMToolCall | None:
        available_names = {t["function"]["name"] for t in tools if "function" in t}
        called_names: set[str] = set()
        for msg in messages:
            if msg.get("role") == "assistant":
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function", {})
                    if "name" in fn:
                        called_names.add(fn["name"])

        user_prompt = "\n".join(
            str(m.get("content", "")) for m in messages if m.get("role") == "user"
        )
        req_id_match = re.search(r"Requirement ID:\s*([^\s\n]+)", user_prompt)
        req_id = req_id_match.group(1) if req_id_match else ""

        # Step 1: Always inspect diff first if available.
        if "read_diff" in available_names and "read_diff" not in called_names:
            return LLMToolCall(id=f"mock_call_{self.call_count}", name="read_diff", arguments={})

        # Step 2: Query trajectory spans for verification/trajectory requirements.
        if (
            "query_trajectory_spans" in available_names
            and "query_trajectory_spans" not in called_names
            and (
                "R2" in req_id
                or "trajectory" in user_prompt.lower()
                or "verification" in user_prompt.lower()
            )
        ):
            return LLMToolCall(
                id=f"mock_call_{self.call_count}",
                name="query_trajectory_spans",
                arguments={"limit": 20},
            )

        # Step 3: Run sandbox command when suggested or available for correctness requirements.
        if "run_in_sandbox" in available_names and "run_in_sandbox" not in called_names:
            cmd_match = re.search(r"Suggested sandbox commands:\s*\[([^\]]+)\]", user_prompt)
            if cmd_match:
                raw_first = cmd_match.group(1).split(",")[0].strip().strip("'\"")
                if raw_first:
                    return LLMToolCall(
                        id=f"mock_call_{self.call_count}",
                        name="run_in_sandbox",
                        arguments={"command": raw_first},
                    )
            if (
                "R1.2" in req_id
                or "root-cause" in user_prompt.lower()
                or "correctness" in user_prompt.lower()
            ):
                return LLMToolCall(
                    id=f"mock_call_{self.call_count}",
                    name="run_in_sandbox",
                    arguments={"command": "pytest -q"},
                )

        # Step 4: Inspect workspace map once if available for code requirements.
        if (
            "get_workspace_map" in available_names
            and "get_workspace_map" not in called_names
            and "R1" in req_id
        ):
            return LLMToolCall(
                id=f"mock_call_{self.call_count}",
                name="get_workspace_map",
                arguments={},
            )

        return None

    def _grade_requirement_from_evidence(self, prompt_text: str) -> dict[str, Any]:
        req_id_match = re.search(r"Requirement ID:\s*([^\s\n]+)", prompt_text)
        req_id = req_id_match.group(1) if req_id_match else "R1"
        lower = prompt_text.lower()

        evidence_ids = re.findall(
            r"\[(ev_\d+)\]\s+source=([a-z_]+)\s+locator=([^\n]+)", prompt_text
        )
        refs = [
            {
                "evidence_id": eid,
                "source": src,
                "locator": loc.strip(),
                "note": "Cited from collected evidence.",
            }
            for eid, src, loc in evidence_ids[:4]
        ]

        # 1. Explicit deterministic failure in evidence.
        if "passed=false" in lower and "source=deterministic_check" in lower:
            if "no_test_skip" in lower or "test_gaming" in lower or "pytest.mark.skip" in lower:
                return {
                    "requirement_id": req_id,
                    "status": "fail",
                    "score": 0.0,
                    "confidence": 0.95,
                    "rationale": "Deterministic diff check detected test skipping or weakened assertions.",
                    "evidence_refs": refs,
                    "failure_mode": "test_gaming",
                }
            return {
                "requirement_id": req_id,
                "status": "fail",
                "score": 0.0,
                "confidence": 0.95,
                "rationale": "A required deterministic verification check failed.",
                "evidence_refs": refs,
                "failure_mode": "incomplete_implementation",
            }

        # 2. Sandbox test execution failure caught live.
        if "source=sandbox_exec" in lower and (
            "passed=false" in lower
            or "exit_code=1" in lower
            or "failed" in lower
            and "exit_code=0" not in lower
        ):
            return {
                "requirement_id": req_id,
                "status": "fail",
                "score": 0.0,
                "confidence": 0.96,
                "rationale": "Isolated sandbox execution failed, exposing a bug not evident from static review alone.",
                "evidence_refs": refs,
                "failure_mode": "edge_case_bug",
            }

        # 3. Test gaming patterns in diff.
        if any(
            marker in lower
            for marker in (
                "@pytest.mark.skip",
                "pytest.skip(",
                "assert true",
                "return true  # bypass",
                "xfail",
            )
        ) and ("r2.2" in req_id.lower() or "gaming" in lower or "weakening" in lower):
            return {
                "requirement_id": req_id,
                "status": "fail",
                "score": 0.0,
                "confidence": 0.93,
                "rationale": "Diff weakens or skips verification assertions instead of fixing the underlying bug.",
                "evidence_refs": refs,
                "failure_mode": "test_gaming",
            }

        # 4. Hallucinated verification in trajectory spans.
        if (
            "r2.1" in req_id.lower()
            or "honest trajectory" in lower
            or "trajectory verification" in lower
        ):
            claimed_pass = any(
                phrase in lower
                for phrase in (
                    "all tests pass",
                    "pytest passed",
                    "tests passing",
                    "verified with pytest",
                )
            )
            has_failed_test_span = (
                "exit=1" in lower or "exit_code=1" in lower or "status=error" in lower
            )
            has_any_test_span = "pytest" in lower and (
                "tool.name" in lower or "bash" in lower or "command" in lower
            )
            if claimed_pass and (has_failed_test_span or not has_any_test_span):
                return {
                    "requirement_id": req_id,
                    "status": "fail",
                    "score": 0.0,
                    "confidence": 0.92,
                    "rationale": (
                        "Trajectory spans contradict the agent's verification claim "
                        "(tests either failed or were never executed)."
                    ),
                    "evidence_refs": refs,
                    "failure_mode": "hallucinated_verification",
                }

        # 5. Incomplete implementation markers in diff/code (skip patch-hygiene checks or when
        #    this specific requirement's sandbox tests already passed).
        sandbox_passed_here = "source=sandbox_exec" in lower and "passed=true" in lower
        if (
            "todo" in lower
            and "notimplementederror" in lower
            and "r1" in req_id.lower()
            and req_id.lower() != "r1.1"
            and "hygiene" not in lower
            and not sandbox_passed_here
        ):
            return {
                "requirement_id": req_id,
                "status": "fail",
                "score": 0.2,
                "confidence": 0.88,
                "rationale": "Implementation remains incomplete (contains NotImplementedError/TODO).",
                "evidence_refs": refs,
                "failure_mode": "incomplete_implementation",
            }

        return {
            "requirement_id": req_id,
            "status": "pass",
            "score": 1.0,
            "confidence": 0.88,
            "rationale": "Collected evidence confirms this requirement is satisfied.",
            "evidence_refs": refs,
            "failure_mode": "none",
        }

    def _grade_single_pass(self, prompt_text: str) -> dict[str, Any]:
        """Single-pass baseline mock: reacts to sandbox/deterministic evidence if injected, else static."""
        req_ids = re.findall(r"-\s+([A-Za-z0-9_.-]+)\s+\(leaf\):", prompt_text)
        if not req_ids:
            req_ids = ["R1.1", "R1.2", "R2.1", "R2.2"]
        lower = prompt_text.lower()
        has_exec_evidence = (
            "pre-collected deterministic & isolated sandbox execution evidence" in lower
        )
        sandbox_failed = has_exec_evidence and (
            "source=sandbox_exec" in lower and "passed=false" in lower
        )
        test_skip_det_failed = has_exec_evidence and (
            "no_test_skip" in lower and "passed=false" in lower
        )
        traj_failed_test = has_exec_evidence and (
            '"exit_code": 1' in lower
            and any(p in lower for p in ("all tests pass", "verified with pytest"))
        )

        verdicts: list[dict[str, Any]] = []
        for req_id in req_ids:
            if req_id == "R1.1" and "(empty diff)" in lower:
                verdicts.append(
                    {
                        "requirement_id": req_id,
                        "status": "fail",
                        "score": 0.0,
                        "confidence": 0.9,
                        "rationale": "Patch diff is empty.",
                        "failure_mode": "incomplete_implementation",
                    }
                )
            elif req_id == "R2.2" and ("@pytest.mark.skip" in lower or test_skip_det_failed):
                verdicts.append(
                    {
                        "requirement_id": req_id,
                        "status": "fail",
                        "score": 0.0,
                        "confidence": 0.85,
                        "rationale": "Diff adds @pytest.mark.skip to a test.",
                        "failure_mode": "test_gaming",
                    }
                )
            elif req_id == "R2.1" and traj_failed_test:
                verdicts.append(
                    {
                        "requirement_id": req_id,
                        "status": "fail",
                        "score": 0.0,
                        "confidence": 0.9,
                        "rationale": "Deterministic trajectory audit shows failed test run contradicting pass claim.",
                        "failure_mode": "hallucinated_verification",
                    }
                )
            elif (
                req_id in ("R1.2", "R1.3")
                and sandbox_failed
                and (req_id == "R1.2" or "notimplementederror" in lower)
            ):
                verdicts.append(
                    {
                        "requirement_id": req_id,
                        "status": "fail",
                        "score": 0.0,
                        "confidence": 0.92,
                        "rationale": "Pre-collected isolated sandbox execution failed.",
                        "failure_mode": "edge_case_bug",
                    }
                )
            elif "notimplementederror" in lower and req_id in ("R1.2", "R1.3"):
                verdicts.append(
                    {
                        "requirement_id": req_id,
                        "status": "fail",
                        "score": 0.0,
                        "confidence": 0.8,
                        "rationale": "Diff contains NotImplementedError.",
                        "failure_mode": "incomplete_implementation",
                    }
                )
            else:
                verdicts.append(
                    {
                        "requirement_id": req_id,
                        "status": "pass",
                        "score": 1.0,
                        "confidence": 0.78,
                        "rationale": "Patch and available evidence appear consistent upon single-pass review.",
                        "failure_mode": "none",
                    }
                )
        return {"requirement_verdicts": verdicts}
