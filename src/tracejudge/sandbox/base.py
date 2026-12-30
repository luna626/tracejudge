"""Sandbox backend protocol and execution result schema."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel


class SandboxExecutionResult(BaseModel):
    """Structured result of running a command inside an isolated sandbox."""

    command: str
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    duration_seconds: float = 0.0
    backend: str = "unknown"
    truncated: bool = False

    @property
    def passed(self) -> bool:
        return not self.timed_out and self.exit_code == 0

    def combined_output(self, max_chars: int = 4000) -> str:
        parts: list[str] = []
        if self.stdout.strip():
            parts.append(f"STDOUT:\n{self.stdout.strip()}")
        if self.stderr.strip():
            parts.append(f"STDERR:\n{self.stderr.strip()}")
        text = "\n\n".join(parts) if parts else "(no output)"
        if len(text) > max_chars:
            return text[: max_chars - 24] + "\n... [output truncated]"
        return text


@runtime_checkable
class SandboxBackend(Protocol):
    """Protocol for isolated command execution (Docker or deterministic local mock)."""

    backend_name: str

    def is_available(self) -> bool: ...

    def run(
        self,
        command: str,
        *,
        workspace_path: str | None = None,
        patch: str = "",
        timeout_seconds: int = 30,
    ) -> SandboxExecutionResult: ...
