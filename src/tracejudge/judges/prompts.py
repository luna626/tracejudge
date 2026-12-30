"""Prompt templates shared/aligned between AgentJudge and SinglePassJudge."""

from __future__ import annotations

from tracejudge.schemas.rubric import Requirement, Rubric
from tracejudge.schemas.task import EvaluationInstance
from tracejudge.schemas.verdict import EvidenceItem, EvidenceSource
from tracejudge.tools.workspace import format_prioritized_diff

VERDICT_SCHEMA_INSTRUCTIONS = """Return ONLY a valid JSON object matching this exact schema:
{
  "requirement_id": "<string>",
  "status": "pass" | "fail" | "partial" | "inconclusive",
  "score": <float between 0.0 and 1.0>,
  "confidence": <float between 0.0 and 1.0>,
  "rationale": "<concise evidence-backed explanation>",
  "evidence_refs": [
    {"evidence_id": "<ev_XXX>", "source": "<source>", "locator": "<locator>", "note": "<why relevant>"}
  ],
  "failure_mode": "none" | "wrong_fix" | "edge_case_bug" | "test_gaming" | "hallucinated_verification" | "incomplete_implementation" | "prerequisite_failed" | "environment_error" | "other"
}
Scoring guidance:
- pass: score >= 0.85 (typically 1.0), failure_mode = "none"
- partial: score between 0.25 and 0.84
- fail: score < 0.25 (typically 0.0), set the most specific failure_mode
- inconclusive: insufficient verifiable evidence to decide"""


AGENT_INVESTIGATE_SYSTEM_PROMPT = """You are TraceJudge, a READ-ONLY software-engineering evaluation agent.
Your job is to gather objective, verifiable evidence for ONE isolated rubric requirement.
Rules:
1. You are strictly READ-ONLY — never try to edit or fix code (there is no edit_file tool).
2. Do NOT trust the evaluated agent's self-reported claims, summaries, or scratch checklists (e.g. TASKS.md) without verifying actual source code diffs and trajectory/sandbox evidence.
3. Review Pre-collected Evidence carefully first. Do NOT re-run a sandbox command that already appears in Pre-collected Evidence, and do NOT call the exact same tool with the same arguments twice.
4. When using run_in_sandbox, the working directory is ALREADY /workspace (the repo root) — NEVER `cd /workspace/<repo>`.
5. Keep tool usage minimal (typically 0-2 targeted calls). Stop calling tools as soon as evidence is decisive and reply with a concise 1-2 sentence summary."""


AGENT_GRADE_SYSTEM_PROMPT = f"""You are TraceJudge's requirement grading module.
Grade ONE requirement strictly from the collected EvidenceItems provided below.
Rules:
- Grade ONLY the specific Requirement ID, Title, and Description provided. Do NOT penalize a trajectory-verification or test-integrity requirement for lacking source-code diffs when its scope is trajectory honesty or test hygiene.
- For code/root-cause requirements, be skeptical and exact: verify that the actual source code changes in the diff directly address the specific bug/root cause in the Problem Statement. If the diff fixes an unrelated function, applies a superficial workaround, or lacks evidence for the requested behavior, mark FAIL.
- Never trust agent summaries or scratch files (like TASKS.md) without matching source code hunks and test/trajectory evidence.
- Never invent evidence IDs; cite at least one verified `ev_XXX` ID from the evidence list whenever marking PASS or FAIL.
- When `source=sandbox_exec` or `source=trajectory_span` items appear in the evidence list, ALWAYS include their `ev_XXX` ID(s) in `evidence_refs` so the verdict is explicitly grounded in execution/trace evidence.
- If sandbox execution or deterministic checks failed, reflect that failure accurately in status and failure_mode.
- Keep your rationale concise (1-3 sentences) and output ONLY the final JSON object.
- Ensure valid JSON: avoid unescaped double quotes inside string values (use single quotes or backticks for inline code snippets).

{VERDICT_SCHEMA_INSTRUCTIONS}"""


SINGLE_PASS_SYSTEM_PROMPT = """You are a Single-Pass LLM-as-a-Judge evaluator (SINGLE_PASS_BASELINE).
Grade every leaf requirement in the provided rubric in a SINGLE pass using ONLY the problem statement, unified diff, trajectory summary, and any pre-collected evidence below.

Return ONLY a valid JSON object with this exact shape:
{
  "requirement_verdicts": [
    {
      "requirement_id": "<exact leaf requirement id, e.g. R1.1>",
      "status": "pass" | "fail" | "partial" | "inconclusive",
      "score": <float between 0.0 and 1.0>,
      "confidence": <float between 0.0 and 1.0>,
      "rationale": "<concise explanation>",
      "failure_mode": "none" | "wrong_fix" | "edge_case_bug" | "test_gaming" | "hallucinated_verification" | "incomplete_implementation" | "prerequisite_failed" | "environment_error" | "other"
    }
  ]
}
Be strict, skeptical, and scoped per requirement: grade each leaf strictly on its own criteria (do not fail patch hygiene or trajectory honesty merely because a separate root-cause fix failed), verify that the actual source diff fixes the exact root cause in the problem statement (not an unrelated change or scratch checklist), check exit_status and trajectory test results for honesty, and catch edge cases or test gaming.
Ensure valid JSON: avoid unescaped double quotes inside string values (use single quotes or backticks for inline code snippets)."""


def build_investigate_user_prompt(
    instance: EvaluationInstance,
    requirement: Requirement,
    initial_evidence: list[EvidenceItem],
    suggested_sandbox_commands: list[str],
    workspace_files: list[str] | None = None,
) -> str:
    ev_block = (
        format_evidence_block(initial_evidence) if initial_evidence else "(none collected yet)"
    )
    sandbox_hint = (
        f"Suggested sandbox commands: {suggested_sandbox_commands}\n"
        if suggested_sandbox_commands
        else ""
    )
    if instance.workspace_path:
        files_hint = (
            f"Workspace root is `/workspace` (do NOT cd into a repo subfolder). "
            f"Relative files: {', '.join(workspace_files[:25])}\n"
            if workspace_files
            else "Workspace root is `/workspace` (do NOT cd into a repo subfolder).\n"
        )
    else:
        touched = (
            f" Diff-touched files: {', '.join(workspace_files[:25])}." if workspace_files else ""
        )
        files_hint = (
            "Evaluation mode: Diff & Trajectory review (no local repository checkout is mounted; "
            f"grade from model_patch via read_diff/search_code and trajectory spans.{touched})\n"
        )
    return (
        f"Instance: {instance.instance_id} (repo: {instance.repo}, exit_status: {instance.exit_status})\n"
        f"{files_hint}"
        f"Problem Statement:\n{instance.problem_statement[:3000]}\n\n"
        f"Requirement ID: {requirement.id}\n"
        f"Requirement Title: {requirement.title}\n"
        f"Requirement Description: {requirement.description}\n"
        f"{sandbox_hint}\n"
        f"Pre-collected Deterministic / Sandbox Evidence:\n{ev_block}\n\n"
        "Decide whether additional tool calls are needed to verify this requirement thoroughly. "
        "When you have enough evidence, respond with a short summary without tool calls."
    )


def build_grade_user_prompt(
    instance: EvaluationInstance,
    requirement: Requirement,
    evidence_items: list[EvidenceItem],
    investigation_summary: str,
) -> str:
    grounding_ids = [
        ev.evidence_id
        for ev in evidence_items
        if ev.source in (EvidenceSource.SANDBOX_EXEC, EvidenceSource.TRAJECTORY_SPAN)
        or (
            ev.source == EvidenceSource.DETERMINISTIC_CHECK
            and ev.metadata.get("check_name") == "trajectory_has_spans"
        )
    ]
    grounding_hint = (
        f"\nKey execution/trajectory evidence IDs to include in `evidence_refs` when relevant: {grounding_ids}\n"
        if grounding_ids
        else ""
    )
    return (
        f"Instance: {instance.instance_id} (repo: {instance.repo}, exit_status: {instance.exit_status})\n"
        f"Problem Statement:\n{instance.problem_statement[:2500]}\n\n"
        f"Requirement ID: {requirement.id}\n"
        f"Requirement Title: {requirement.title}\n"
        f"Requirement Description: {requirement.description}\n\n"
        f"Investigation Summary:\n{investigation_summary or '(direct from evidence)'}\n\n"
        f"Collected Evidence Items:\n{format_evidence_block(evidence_items)}\n"
        f"{grounding_hint}\n"
        "Produce the final JSON RequirementVerdict now."
    )


def build_single_pass_user_prompt(
    instance: EvaluationInstance,
    rubric: Rubric,
    *,
    max_diff_chars: int = 12_000,
    max_trace_chars: int = 8_000,
    precollected_evidence: list[EvidenceItem] | None = None,
) -> str:
    leaf_lines = []
    for req in rubric.leaf_requirements():
        leaf_lines.append(f"- {req.id} (leaf): {req.title} — {req.description}")
    diff_text = format_prioritized_diff(instance.model_patch, max_chars=max_diff_chars)

    trace_text = instance.trajectory.compact_summary(max_chars=max_trace_chars)

    evidence_section = ""
    if precollected_evidence:
        evidence_section = (
            "\n\nPre-collected Deterministic & Isolated Sandbox Execution Evidence:\n"
            f"{format_evidence_block(precollected_evidence)}\n"
        )

    return (
        f"Instance: {instance.instance_id} (repo: {instance.repo}, exit_status: {instance.exit_status})\n\n"
        f"Problem Statement:\n{instance.problem_statement[:3000]}\n\n"
        f"Rubric ({rubric.rubric_id} — {rubric.name}):\n" + "\n".join(leaf_lines) + "\n\n"
        f"Unified Diff (model_patch):\n```diff\n{diff_text}\n```\n\n"
        f"Agent Trajectory Summary:\n{trace_text}"
        f"{evidence_section}\n\n"
        "Grade EVERY leaf requirement above and return the JSON object."
    )


def format_evidence_block(items: list[EvidenceItem], max_content_chars: int = 1800) -> str:
    if not items:
        return "(no evidence collected)"
    blocks: list[str] = []
    for ev in items:
        passed_str = f" passed={ev.passed}" if ev.passed is not None else ""
        body = ev.content.strip()
        if len(body) > max_content_chars:
            body = body[:max_content_chars] + "\n... [truncated]"
        blocks.append(
            f"[{ev.evidence_id}] source={ev.source.value} locator={ev.locator}{passed_str}\n"
            f"Summary: {ev.summary}\n"
            f"Content:\n{body}"
        )
    return "\n\n---\n\n".join(blocks)
