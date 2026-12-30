"""Zero-Docker deterministic mock sandbox for unit tests and CI fallback."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from tracejudge.sandbox.base import SandboxExecutionResult
from tracejudge.sandbox.patching import cleanup_ephemeral_workspace, create_ephemeral_workspace


class LocalMockSandbox:
    """Deterministic fallback sandbox.

    By default returns canned results (safe, zero subprocess execution).
    When `execute_pytest_locally=True`, runs pytest/python commands in an ephemeral
    copy of the workspace using the current Python interpreter — handy in CI
    environments without a Docker daemon.
    """

    backend_name = "local_mock"

    def __init__(
        self,
        canned_results: dict[str, SandboxExecutionResult] | None = None,
        *,
        execute_pytest_locally: bool = False,
        default_exit_code: int = 0,
        default_stdout: str = "Mock sandbox execution succeeded (no Docker daemon used).",
    ) -> None:
        self._canned = dict(canned_results or {})
        self.execute_pytest_locally = execute_pytest_locally
        self.default_exit_code = default_exit_code
        self.default_stdout = default_stdout
        self.history: list[str] = []

    def is_available(self) -> bool:
        return True

    def run(
        self,
        command: str,
        *,
        workspace_path: str | None = None,
        patch: str = "",
        timeout_seconds: int = 30,
    ) -> SandboxExecutionResult:
        self.history.append(command)
        started = time.perf_counter()

        # 1. Exact or substring canned match.
        if command in self._canned:
            return self._canned[command]
        for key, result in self._canned.items():
            if key in command:
                return result

        # 2. Optional safe local pytest runner for Docker-less test environments.
        if self.execute_pytest_locally and workspace_path:
            return self._run_local_ephemeral(command, workspace_path, patch, timeout_seconds)

        elapsed = time.perf_counter() - started
        return SandboxExecutionResult(
            command=command,
            exit_code=self.default_exit_code,
            stdout=self.default_stdout,
            duration_seconds=round(elapsed, 4),
            backend=self.backend_name,
        )

    def _run_local_ephemeral(
        self,
        command: str,
        workspace_path: str,
        patch: str,
        timeout_seconds: int,
    ) -> SandboxExecutionResult:
        ephemeral_repo: Path | None = None
        started = time.perf_counter()
        try:
            ephemeral_repo = create_ephemeral_workspace(workspace_path, patch=patch)
            normalized = command.strip()
            if normalized.startswith("pytest"):
                args = [sys.executable, "-m", "pytest", *normalized.split()[1:]]
            elif normalized.startswith("python "):
                args = [sys.executable, *normalized.split()[1:]]
            else:
                return SandboxExecutionResult(
                    command=command,
                    exit_code=126,
                    stderr=f"LocalMockSandbox only permits pytest/python commands locally; blocked: {command}",
                    backend=self.backend_name,
                )

            proc = subprocess.run(
                args,
                cwd=str(ephemeral_repo),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            elapsed = time.perf_counter() - started
            return SandboxExecutionResult(
                command=command,
                exit_code=proc.returncode,
                stdout=proc.stdout[:16_384],
                stderr=proc.stderr[:16_384],
                duration_seconds=round(elapsed, 4),
                backend="local_mock_subprocess",
            )
        except subprocess.TimeoutExpired:
            elapsed = time.perf_counter() - started
            return SandboxExecutionResult(
                command=command,
                exit_code=124,
                stderr=f"Timed out after {timeout_seconds}s",
                timed_out=True,
                duration_seconds=round(elapsed, 4),
                backend="local_mock_subprocess",
            )
        except Exception as exc:
            elapsed = time.perf_counter() - started
            return SandboxExecutionResult(
                command=command,
                exit_code=1,
                stderr=f"Local mock execution error: {exc}",
                duration_seconds=round(elapsed, 4),
                backend="local_mock_subprocess",
            )
        finally:
            if ephemeral_repo is not None:
                cleanup_ephemeral_workspace(ephemeral_repo)
