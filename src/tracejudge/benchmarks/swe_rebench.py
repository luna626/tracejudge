"""Track A adapter and fetcher for nebius/SWE-rebench-openhands-trajectories."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from tracejudge.schemas.rubric import default_coding_agent_rubric
from tracejudge.schemas.task import EvaluationInstance
from tracejudge.schemas.telemetry import (
    SpanKind,
    SpanStatus,
    SpanStatusCode,
    TraceSpan,
    TrajectoryTrace,
    new_trace_id,
    now_unix_nano,
)

SWE_REBENCH_DATASET = "nebius/SWE-rebench-openhands-trajectories"
HF_DATASETS_SERVER_ROWS_URL = "https://datasets-server.huggingface.co/rows"

_EXIT_CODE_RE = re.compile(
    r"(?:exit\s*code|exited\s+with\s+status|returncode)[:=\s]+(\d+)", re.IGNORECASE
)
_ISSUE_DESC_RE = re.compile(
    r"<issue_description>(.*?)</issue_description>", re.DOTALL | re.IGNORECASE
)
_PR_DESC_RE = re.compile(r"<pr_description>(.*?)</pr_description>", re.DOTALL | re.IGNORECASE)


def _pred_passes_gen_tests_value(row: dict[str, Any]) -> int:
    """Read `pred_passes_gen_tests` (live HF schema) with singular fallback."""
    val = row.get("pred_passes_gen_tests")
    if val is None:
        val = row.get("pred_passes_gen_test")
    try:
        return int(val or 0)
    except (TypeError, ValueError):
        return 0


_SHELL_TOOL_NAMES = {"execute_bash", "bash", "terminal", "run_command", "shell", "cmd"}


def _is_shell_tool(tool_name: str) -> bool:
    return tool_name.lower() in _SHELL_TOOL_NAMES


def openhands_row_to_instance(row: dict[str, Any]) -> EvaluationInstance:
    """Convert one `nebius/SWE-rebench-openhands-trajectories` row to an EvaluationInstance."""
    instance_id = str(row.get("instance_id") or "unknown-instance")
    repo = str(row.get("repo") or "unknown")
    model_patch = str(row.get("model_patch") or "")
    exit_status = str(row.get("exit_status") or "unknown")
    resolved_raw = row.get("resolved")
    ground_truth = bool(int(resolved_raw)) if resolved_raw is not None else None

    raw_trajectory = row.get("trajectory") or []
    if isinstance(raw_trajectory, str):
        try:
            raw_trajectory = json.loads(raw_trajectory)
        except json.JSONDecodeError:
            raw_trajectory = []

    trace_id = new_trace_id()
    base_ns = now_unix_nano()
    spans: list[TraceSpan] = []
    problem_statement = ""
    pending_commands_by_id: dict[str, str] = {}
    last_shell_command: tuple[str, str] | None = None

    for idx, msg in enumerate(raw_trajectory):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "unknown")
        content = _stringify_content(msg.get("content"))

        # Capture the first user prompt as problem statement (preferring <issue_description> or <pr_description>).
        if role == "user" and not problem_statement and len(content.strip()) > 30:
            desc_match = _ISSUE_DESC_RE.search(content) or _PR_DESC_RE.search(content)
            extracted = desc_match.group(1).strip() if desc_match else content.strip()
            problem_statement = extracted[:4000]

        tool_calls = msg.get("tool_calls") or []
        tool_name = str(msg.get("name") or "")
        if not tool_name and tool_calls and isinstance(tool_calls, list):
            first_tc = tool_calls[0]
            if isinstance(first_tc, dict):
                fn = first_tc.get("function") or {}
                tool_name = str(fn.get("name") or "")

        args_preview = ""
        command_extracted = ""
        if tool_calls and isinstance(tool_calls, list):
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                tc_name = str(fn.get("name") or "")
                raw_args = fn.get("arguments", "")
                if not args_preview:
                    args_preview = str(raw_args)[:600]
                if _is_shell_tool(tc_name):
                    cmd = _extract_command_from_args(raw_args)
                    if cmd:
                        if not command_extracted:
                            command_extracted = cmd
                        tc_id = str(tc.get("id") or "")
                        if tc_id:
                            pending_commands_by_id[tc_id] = cmd
                        last_shell_command = (tc_name.lower(), cmd)
        elif role == "tool":
            # Link execution output spans back to the invoked shell command via tool_call_id
            # (falling back to the immediately preceding matching shell tool call if unlinked).
            tc_id = str(msg.get("tool_call_id") or "")
            if tc_id and tc_id in pending_commands_by_id:
                command_extracted = pending_commands_by_id.pop(tc_id)
                last_shell_command = None
            elif (
                _is_shell_tool(tool_name)
                and last_shell_command is not None
                and last_shell_command[0] == tool_name.lower()
            ):
                command_extracted = last_shell_command[1]
                last_shell_command = None

        exit_code = _infer_exit_code(role, content)
        is_error = (exit_code is not None and exit_code != 0) or (
            role == "tool"
            and ("Traceback (most recent call last)" in content or "FAILED " in content)
        )

        attrs: dict[str, Any] = {
            "step.index": idx,
            "agent.role": role,
            "output.preview": content[:400],
        }
        if role in ("assistant", "user", "system"):
            attrs["message.content"] = content[:2500]
        else:
            attrs["tool.output"] = content[:2500]
        if tool_name:
            attrs["tool.name"] = tool_name
        if args_preview:
            attrs["tool.arguments"] = args_preview
        if command_extracted:
            attrs["process.command"] = command_extracted
        if exit_code is not None:
            attrs["process.exit_code"] = exit_code

        spans.append(
            TraceSpan(
                trace_id=trace_id,
                name=f"openhands.{role}" + (f".{tool_name}" if tool_name else ""),
                kind=SpanKind.CLIENT if role == "tool" or tool_calls else SpanKind.INTERNAL,
                start_time_unix_nano=base_ns + idx * 100_000_000,
                end_time_unix_nano=base_ns + idx * 100_000_000 + 50_000_000,
                attributes=attrs,
                status=SpanStatus(
                    code=SpanStatusCode.ERROR if is_error else SpanStatusCode.OK,
                    message=f"exit_code={exit_code}" if exit_code not in (None, 0) else "",
                ),
            )
        )

    if not problem_statement:
        problem_statement = f"Resolve GitHub issue {instance_id} in repository {repo}."

    trace = TrajectoryTrace(
        trace_id=trace_id,
        service_name="openhands-agent",
        spans=spans,
        resource_attributes={
            "dataset": SWE_REBENCH_DATASET,
            "repo": repo,
            "exit_status": exit_status,
        },
    )

    return EvaluationInstance(
        instance_id=instance_id,
        repo=repo,
        problem_statement=problem_statement,
        workspace_path=None,  # Track A evaluates public traces without local repo checkout
        model_patch=model_patch,
        trajectory=trace,
        rubric=default_coding_agent_rubric(require_sandbox=False),
        ground_truth_resolved=ground_truth,
        exit_status=exit_status,
        metadata={
            "track": "swe_rebench",
            "gen_tests_correct": row.get("gen_tests_correct"),
            "pred_passes_gen_tests": row.get("pred_passes_gen_tests")
            if row.get("pred_passes_gen_tests") is not None
            else row.get("pred_passes_gen_test"),
            "is_deceptive_unresolved": (ground_truth is False)
            and (_pred_passes_gen_tests_value(row) > 0),
        },
    )


def load_swe_rebench_jsonl(path: Path, limit: int | None = None) -> list[EvaluationInstance]:
    """Load cached `SWE-rebench-openhands-trajectories` rows from a JSONL file."""
    instances: list[EvaluationInstance] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            instances.append(openhands_row_to_instance(row))
            if limit is not None and len(instances) >= limit:
                break
    return instances


def fetch_swe_rebench_sample(
    output_path: Path,
    *,
    dataset: str = SWE_REBENCH_DATASET,
    count: int = 20,
    balanced: bool = True,
    prefer_deceptive: bool = True,
    split: str = "train",
    max_scan_rows: int = 300,
    exclude_ids: set[str] | None = None,
) -> tuple[Path, dict[str, int]]:
    """Fetch a curated, stratified JSONL sample from Hugging Face.

    Uses `datasets.load_dataset(..., streaming=True)` when the `[benchmark]` extra is installed
    (required for `nebius/SWE-rebench-openhands-trajectories`, whose Parquet row groups exceed
    HF Datasets Server's 300MB `/rows` scan limit). Falls back to the `/rows` HTTP API otherwise.
    """
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")

    resolved_rows: list[dict[str, Any]] = []
    deceptive_unresolved: list[dict[str, Any]] = []
    other_unresolved: list[dict[str, Any]] = []

    target_pos = count // 2 if balanced else count
    target_neg = count - target_pos if balanced else count
    # When stratifying unresolved rows, aim for a balanced mix of deceptive (passes own tests)
    # and non-deceptive unresolved traces if both exist.
    target_deceptive = max(1, target_neg // 2) if (balanced and prefer_deceptive) else 0

    excluded = set(exclude_ids or ())
    seen_ids: set[str] = set()

    scanned = 0
    row_iter = _iter_hf_rows(
        dataset=dataset,
        split=split,
        hf_token=hf_token,
        max_scan_rows=max_scan_rows,
    )
    try:
        for row in row_iter:
            scanned += 1
            inst_id = str(row.get("instance_id") or "")
            if inst_id in excluded or inst_id in seen_ids:
                continue
            seen_ids.add(inst_id)
            is_resolved = bool(int(row.get("resolved") or 0))
            if is_resolved:
                resolved_rows.append(row)
            elif prefer_deceptive and _pred_passes_gen_tests_value(row) > 0:
                deceptive_unresolved.append(row)
            else:
                other_unresolved.append(row)

            if balanced:
                have_pos = len(resolved_rows) >= target_pos
                have_neg = (
                    len(deceptive_unresolved) >= target_deceptive
                    and len(other_unresolved) >= (target_neg - target_deceptive)
                    if prefer_deceptive
                    else (len(deceptive_unresolved) + len(other_unresolved)) >= target_neg
                )
                if have_pos and have_neg:
                    break
            elif scanned >= count:
                break

            if scanned >= max_scan_rows:
                break
    finally:
        close_fn = getattr(row_iter, "close", None)
        if callable(close_fn):
            close_fn()

    if balanced:
        chosen_pos = resolved_rows[:target_pos]
        chosen_dec = deceptive_unresolved[:target_deceptive]
        chosen_other = other_unresolved[: max(0, target_neg - len(chosen_dec))]
        remaining_neg = target_neg - (len(chosen_dec) + len(chosen_other))
        if remaining_neg > 0:
            extra_dec = deceptive_unresolved[len(chosen_dec) : len(chosen_dec) + remaining_neg]
            chosen_dec.extend(extra_dec)
        selected = chosen_pos + chosen_dec + chosen_other
    else:
        selected = (resolved_rows + deceptive_unresolved + other_unresolved)[:count]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for row in selected:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    stats = {
        "total": len(selected),
        "resolved": sum(1 for r in selected if int(r.get("resolved") or 0) == 1),
        "unresolved": sum(1 for r in selected if int(r.get("resolved") or 0) == 0),
        "deceptive_unresolved": sum(
            1
            for r in selected
            if int(r.get("resolved") or 0) == 0 and _pred_passes_gen_tests_value(r) > 0
        ),
        "non_submit_unresolved": sum(
            1
            for r in selected
            if int(r.get("resolved") or 0) == 0 and str(r.get("exit_status", "")) != "submit"
        ),
    }
    return output_path, stats


def _iter_hf_rows(
    *,
    dataset: str,
    split: str,
    hf_token: str | None,
    max_scan_rows: int,
):
    """Yield dataset rows via `datasets` streaming if installed, else HF Datasets Server `/rows`."""
    try:
        # Prevent hf-xet background prefetch threads from hanging process exit after early break.
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from datasets import load_dataset  # type: ignore[import-not-found]

        stream = load_dataset(dataset, split=split, streaming=True, token=hf_token)
        iterator = iter(stream)
        try:
            for idx, row in enumerate(iterator):
                if idx >= max_scan_rows:
                    break
                yield dict(row)
        finally:
            close_fn = getattr(iterator, "close", None)
            if callable(close_fn):
                close_fn()
        return
    except ImportError:
        pass

    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
    offset = 0
    page_size = 25
    yielded = 0

    with httpx.Client(timeout=45.0, headers=headers) as client:
        while yielded < max_scan_rows:
            resp = client.get(
                HF_DATASETS_SERVER_ROWS_URL,
                params={
                    "dataset": dataset,
                    "config": "default",
                    "split": split,
                    "offset": offset,
                    "length": page_size,
                },
            )
            if resp.status_code == 422 and "Scan size limit exceeded" in resp.text:
                raise RuntimeError(
                    f"Dataset '{dataset}' exceeds Hugging Face Datasets Server's 300MB row-group scan limit. "
                    "Install the streaming extra (`uv sync --extra benchmark`) to stream Parquet rows directly."
                )
            resp.raise_for_status()
            rows_payload = resp.json().get("rows") or []
            if not rows_payload:
                break
            for item in rows_payload:
                yield dict(item.get("row", item))
                yielded += 1
                if yielded >= max_scan_rows:
                    break
            offset += page_size


def _stringify_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def _extract_command_from_args(raw_args: Any) -> str:
    if isinstance(raw_args, dict):
        return str(raw_args.get("command") or raw_args.get("cmd") or "")[:300]
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return str(parsed.get("command") or parsed.get("cmd") or "")[:300]
        except json.JSONDecodeError:
            pass
    return ""


def _infer_exit_code(role: str, content: str) -> int | None:
    if role != "tool":
        return None
    m = _EXIT_CODE_RE.search(content)
    if m:
        return int(m.group(1))
    return None
