"""Unified JudgeToolkit exposing workspace, trajectory, and sandbox tools with OTel tracing."""

from __future__ import annotations

from typing import Any

from tracejudge.sandbox.base import SandboxBackend
from tracejudge.schemas.telemetry import (
    SpanKind,
    SpanStatus,
    SpanStatusCode,
    TraceSpan,
    now_unix_nano,
)
from tracejudge.schemas.verdict import EvidenceItem, EvidenceSource
from tracejudge.tools.trajectory import TrajectoryInspector
from tracejudge.tools.workspace import WorkspaceInspector


class JudgeToolkit:
    """Binds workspace, diff, trajectory, and sandbox tools and records EvidenceItems."""

    def __init__(
        self,
        *,
        workspace: WorkspaceInspector,
        trajectory: TrajectoryInspector,
        sandbox: SandboxBackend | None,
        trace_id: str,
        workspace_path: str | None = None,
        model_patch: str = "",
        sandbox_timeout_seconds: int = 30,
    ) -> None:
        self.workspace = workspace
        self.trajectory = trajectory
        self.sandbox = sandbox
        self.trace_id = trace_id
        self.workspace_path = workspace_path
        self.model_patch = model_patch
        self.sandbox_timeout_seconds = sandbox_timeout_seconds
        self._evidence_counter = 0

    def next_evidence_id(self) -> str:
        self._evidence_counter += 1
        return f"ev_{self._evidence_counter:03d}"

    def tool_definitions(
        self,
        *,
        allow_sandbox: bool = True,
        allowed_tools: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return OpenAI-compatible tool specs for the LangGraph investigation loop."""
        tools: list[dict[str, Any]] = [
            {
                "type": "function",
                "function": {
                    "name": "get_workspace_map",
                    "description": "List workspace files and Python AST class/function structure.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_diff",
                    "description": "Read the agent's unified code diff (model_patch).",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file_slice",
                    "description": "Read a specific 1-indexed line range from a file in the patched workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Relative file path in workspace.",
                            },
                            "start_line": {"type": "integer", "default": 1},
                            "end_line": {"type": "integer", "default": 120},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_code",
                    "description": "Search workspace files (or diff) for a regex or text pattern.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {
                                "type": "string",
                                "description": "Regex or text to search for.",
                            }
                        },
                        "required": ["pattern"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "query_trajectory_spans",
                    "description": "Query OTel trajectory spans by role, tool name, error status, or keyword.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "role": {"type": "string"},
                            "tool_name": {"type": "string"},
                            "errors_only": {"type": "boolean", "default": False},
                            "text_contains": {"type": "string"},
                            "limit": {"type": "integer", "default": 15},
                        },
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_span_detail",
                    "description": "Inspect full attributes and output of a single trajectory span by index or span_id prefix.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "span_ref": {
                                "type": "string",
                                "description": "Span index (e.g. '3') or span_id prefix.",
                            }
                        },
                        "required": ["span_ref"],
                    },
                },
            },
        ]

        if allow_sandbox and self.sandbox is not None and self.workspace_path:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "run_in_sandbox",
                        "description": (
                            "Execute a shell/test command (e.g. 'pytest -q' or 'python -c ...') against "
                            "the patched workspace inside a network-isolated Docker sandbox. "
                            "Working directory is ALREADY /workspace (the repository root) — run commands "
                            "directly and NEVER run 'cd /workspace/<repo>'."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "command": {
                                    "type": "string",
                                    "description": "Command to execute in /workspace.",
                                }
                            },
                            "required": ["command"],
                        },
                    },
                }
            )

        if allowed_tools is not None:
            allowed_set = set(allowed_tools)
            tools = [t for t in tools if t["function"]["name"] in allowed_set]

        return tools

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        requirement_id: str,
    ) -> tuple[str, EvidenceItem, TraceSpan, bool]:
        """Dispatch a tool call and return (output_text, evidence_item, otel_span, is_sandbox_call)."""
        start_ns = now_unix_nano()
        is_sandbox = False
        passed: bool | None = None
        status_code = SpanStatusCode.OK
        status_msg = ""
        metadata: dict[str, Any] = {"tool": tool_name, "arguments": arguments}

        try:
            if tool_name == "get_workspace_map":
                output = self.workspace.get_workspace_map()
                source = EvidenceSource.WORKSPACE_FILE
                locator = "workspace:map"
                summary = "Workspace file tree and Python AST map"
            elif tool_name == "read_diff":
                output = self.workspace.read_diff()
                source = EvidenceSource.DIFF
                locator = "model_patch"
                summary = f"Unified diff ({len(self.model_patch)} chars)"
            elif tool_name == "read_file_slice":
                rel_path = str(arguments.get("path", ""))
                start_line = int(arguments.get("start_line", 1))
                end_line = int(arguments.get("end_line", 120))
                output = self.workspace.read_file_slice(rel_path, start_line, end_line)
                source = EvidenceSource.WORKSPACE_FILE
                locator = f"{rel_path}:L{start_line}-L{end_line}"
                summary = f"Read {locator}"
            elif tool_name == "search_code":
                pattern = str(arguments.get("pattern", ""))
                output = self.workspace.search_code(pattern)
                source = EvidenceSource.WORKSPACE_FILE
                locator = f"search:{pattern}"
                summary = f"Code search for '{pattern}'"
            elif tool_name == "query_trajectory_spans":
                output = self.trajectory.query_spans(
                    role=arguments.get("role"),
                    tool_name=arguments.get("tool_name"),
                    errors_only=bool(arguments.get("errors_only", False)),
                    text_contains=arguments.get("text_contains"),
                    limit=int(arguments.get("limit", 15)),
                )
                source = EvidenceSource.TRAJECTORY_SPAN
                locator = f"trace:{self.trajectory.trace.trace_id[:12]}"
                summary = "Queried trajectory spans"
            elif tool_name == "get_span_detail":
                span_ref = str(arguments.get("span_ref", "0"))
                output = self.trajectory.get_span_detail(span_ref)
                source = EvidenceSource.TRAJECTORY_SPAN
                locator = f"span:{span_ref}"
                summary = f"Inspected span detail ({span_ref})"
            elif tool_name == "run_in_sandbox":
                is_sandbox = True
                command = str(arguments.get("command", "pytest -q"))
                if self.sandbox is None or not self.workspace_path:
                    output = "Sandbox execution unavailable (no local workspace or sandbox backend configured)."
                    passed = None
                    status_code = SpanStatusCode.ERROR
                    status_msg = "sandbox unavailable"
                else:
                    res = self.sandbox.run(
                        command,
                        workspace_path=self.workspace_path,
                        patch=self.model_patch,
                        timeout_seconds=self.sandbox_timeout_seconds,
                    )
                    passed = res.passed
                    metadata.update(
                        {
                            "exit_code": res.exit_code,
                            "timed_out": res.timed_out,
                            "backend": res.backend,
                            "duration_seconds": res.duration_seconds,
                        }
                    )
                    output = (
                        f"Sandbox ({res.backend}) command: {res.command}\n"
                        f"exit_code={res.exit_code} timed_out={res.timed_out} passed={res.passed}\n"
                        f"{res.combined_output()}"
                    )
                    if not res.passed:
                        status_code = SpanStatusCode.ERROR
                        status_msg = f"exit_code={res.exit_code}"
                source = EvidenceSource.SANDBOX_EXEC
                locator = f"sandbox:{command}"
                summary = f"Sandbox run '{command}' -> passed={passed}"
            else:
                output = f"Unknown tool '{tool_name}'."
                source = EvidenceSource.DETERMINISTIC_CHECK
                locator = f"tool:{tool_name}"
                summary = f"Unknown tool call: {tool_name}"
                status_code = SpanStatusCode.ERROR
                status_msg = "unknown tool"
        except Exception as exc:
            output = f"Tool '{tool_name}' raised error: {exc}"
            source = EvidenceSource.DETERMINISTIC_CHECK
            locator = f"tool:{tool_name}"
            summary = f"Tool error in {tool_name}"
            status_code = SpanStatusCode.ERROR
            status_msg = str(exc)

        end_ns = now_unix_nano()
        evidence = EvidenceItem(
            evidence_id=self.next_evidence_id(),
            requirement_id=requirement_id,
            source=source,
            locator=locator,
            summary=summary,
            content=output[:4000],
            passed=passed,
            metadata=metadata,
        )
        span = TraceSpan(
            trace_id=self.trace_id,
            name=f"judge.tool.{tool_name}",
            kind=SpanKind.CLIENT if is_sandbox else SpanKind.INTERNAL,
            start_time_unix_nano=start_ns,
            end_time_unix_nano=end_ns,
            attributes={
                "requirement.id": requirement_id,
                "tool.name": tool_name,
                "evidence.id": evidence.evidence_id,
                "evidence.locator": locator,
                "evidence.passed": passed if passed is not None else "n/a",
                "output.preview": output[:300],
            },
            status=SpanStatus(code=status_code, message=status_msg),
        )
        return output, evidence, span, is_sandbox
