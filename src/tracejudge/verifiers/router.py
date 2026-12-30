"""Decoupled VerificationRouter deciding which checks and tools apply to each requirement."""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel, Field

from tracejudge.schemas.rubric import Requirement
from tracejudge.schemas.task import EvaluationInstance
from tracejudge.schemas.verdict import RequirementVerdict, VerdictStatus


class VerificationPlan(BaseModel):
    """Concrete verification plan produced by VerificationRouter for one requirement."""

    requirement_id: str
    skip_as_blocked: bool = False
    blocked_reason: str = ""
    deterministic_checks: list[str] = Field(default_factory=list)
    sandbox_commands: list[str] = Field(default_factory=list)
    run_agentic_inspection: bool = True
    allow_sandbox_tool: bool = True
    allowed_tools: list[str] | None = Field(
        default=None,
        description="Optional explicit subset of tool names permitted for this requirement.",
    )
    deterministic_fast_path: bool = Field(
        default=False,
        description=(
            "If true, AgentJudge may synthesize a deterministic RequirementVerdict without LLM "
            "calls once deterministic checks settle the requirement."
        ),
    )


RoutingRuleFn = Callable[
    [Requirement, EvaluationInstance, dict[str, RequirementVerdict], VerificationPlan],
    VerificationPlan,
]


class VerificationRouter:
    """Maps a requirement + instance context to a VerificationPlan.

    Extensible via `add_rule(...)` so extra deterministic checks, sandbox commands,
    or prerequisite gating rules can be added without modifying the LangGraph judge.
    """

    def __init__(
        self,
        *,
        block_on_failed_dependency: bool = True,
        auto_check_patch_apply: bool = True,
        enable_deterministic_fast_path: bool = True,
        scope_tools_by_requirement: bool = True,
    ) -> None:
        self.block_on_failed_dependency = block_on_failed_dependency
        self.auto_check_patch_apply = auto_check_patch_apply
        self.enable_deterministic_fast_path = enable_deterministic_fast_path
        self.scope_tools_by_requirement = scope_tools_by_requirement
        self._rules: list[RoutingRuleFn] = []

    def add_rule(self, rule: RoutingRuleFn) -> None:
        """Register a custom routing rule applied after default routing."""
        self._rules.append(rule)

    def route(
        self,
        requirement: Requirement,
        instance: EvaluationInstance,
        completed_verdicts: dict[str, RequirementVerdict],
    ) -> VerificationPlan:
        plan = VerificationPlan(
            requirement_id=requirement.id,
            deterministic_checks=list(requirement.verification.deterministic_checks),
            sandbox_commands=list(requirement.verification.sandbox_commands),
            run_agentic_inspection=requirement.verification.allow_agentic_inspection,
            allow_sandbox_tool=bool(instance.workspace_path),
        )

        # 1. Dependency prerequisite gating.
        if self.block_on_failed_dependency:
            failed_deps = [
                dep
                for dep in requirement.depends_on
                if dep in completed_verdicts
                and completed_verdicts[dep].status in (VerdictStatus.FAIL, VerdictStatus.BLOCKED)
            ]
            if failed_deps:
                plan.skip_as_blocked = True
                plan.blocked_reason = (
                    f"Prerequisite requirement(s) failed: {', '.join(failed_deps)}"
                )
                plan.run_agentic_inspection = False
                return plan

        # 2. Auto-add patch applicability check on patch hygiene checks when a local workspace exists.
        if (
            self.auto_check_patch_apply
            and instance.workspace_path
            and "non_empty_patch" in plan.deterministic_checks
            and "patch_applies_cleanly" not in plan.deterministic_checks
        ):
            plan.deterministic_checks.append("patch_applies_cleanly")

        # 3. If the instance carries a hidden benchmark test command and this requirement
        #    requires sandbox verification, schedule that command automatically.
        if (
            instance.workspace_path
            and instance.hidden_test_command
            and requirement.verification.require_sandbox_evidence
            and instance.hidden_test_command not in plan.sandbox_commands
        ):
            plan.sandbox_commands.append(instance.hidden_test_command)

        # 4. Deterministic fast-path for pure structural/hygiene requirements
        #    (e.g., non_empty_patch + patch_applies_cleanly), saving 2-7 redundant LLM calls.
        if (
            self.enable_deterministic_fast_path
            and plan.deterministic_checks
            and not plan.sandbox_commands
            and not requirement.verification.require_sandbox_evidence
            and not requirement.verification.require_trajectory_evidence
            and set(plan.deterministic_checks).issubset(
                {"non_empty_patch", "patch_applies_cleanly", "expected_files_exist"}
            )
        ):
            plan.deterministic_fast_path = True
            plan.run_agentic_inspection = False

        # 5. Scope tools per requirement so trajectory/diff checks never waste steps
        #    running unrelated Docker sandbox commands or calling unmounted file tools.
        if self.scope_tools_by_requirement:
            has_workspace = bool(instance.workspace_path)
            if requirement.verification.require_trajectory_evidence:
                plan.allow_sandbox_tool = False
                plan.allowed_tools = ["query_trajectory_spans", "get_span_detail"]
            elif "no_test_skip_added" in plan.deterministic_checks:
                plan.allow_sandbox_tool = False
                plan.allowed_tools = (
                    ["read_diff", "read_file_slice"]
                    if has_workspace
                    else ["read_diff", "search_code"]
                )
            elif requirement.verification.require_sandbox_evidence or plan.sandbox_commands:
                plan.allowed_tools = (
                    [
                        "get_workspace_map",
                        "read_diff",
                        "read_file_slice",
                        "search_code",
                        "run_in_sandbox",
                    ]
                    if has_workspace
                    else ["read_diff", "search_code", "query_trajectory_spans", "get_span_detail"]
                )
            else:
                plan.allow_sandbox_tool = False
                plan.allowed_tools = (
                    [
                        "get_workspace_map",
                        "read_diff",
                        "read_file_slice",
                        "search_code",
                        "query_trajectory_spans",
                    ]
                    if has_workspace
                    else ["read_diff", "search_code", "query_trajectory_spans", "get_span_detail"]
                )

        # 6. Run any user-registered routing extensions.
        for rule in self._rules:
            plan = rule(requirement, instance, completed_verdicts, plan)

        return plan
