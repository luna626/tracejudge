"""Network-isolated Docker sandbox (linux/arm64-friendly) for active test execution."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

from pydantic import BaseModel, Field

from tracejudge.sandbox.base import SandboxExecutionResult
from tracejudge.sandbox.patching import cleanup_ephemeral_workspace, create_ephemeral_workspace

MACOS_DOCKER_FALLBACKS: tuple[str, ...] = (
    "/Applications/Docker.app/Contents/Resources/bin/docker",
    "/usr/local/bin/docker",
    "/opt/homebrew/bin/docker",
)


def resolve_docker_binary() -> str | None:
    """Locate the `docker` CLI binary on PATH or standard macOS install locations."""
    found = shutil.which("docker")
    if found:
        return found
    home_bin = Path.home() / ".docker" / "bin" / "docker"
    if home_bin.is_file() and os.access(home_bin, os.X_OK):
        return str(home_bin)
    for candidate in MACOS_DOCKER_FALLBACKS:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


class DockerSandboxConfig(BaseModel):
    image: str = "tracejudge-sandbox:py313"
    dockerfile: str = "docker/Dockerfile.sandbox"
    memory_limit: str = "512m"
    cpu_limit: str = "1.0"
    pids_limit: int = 128
    default_timeout_seconds: int = 30
    max_output_bytes: int = 16_384
    auto_build_image: bool = True
    tmpfs_size: str = "64m"
    extra_env: dict[str, str] = Field(default_factory=dict)


class DockerSandbox:
    """Runs commands inside a network-isolated, ephemeral Docker container."""

    backend_name = "docker"

    def __init__(
        self, config: DockerSandboxConfig | None = None, repo_root: Path | None = None
    ) -> None:
        self.config = config or DockerSandboxConfig()
        self._docker_bin = resolve_docker_binary()
        self._repo_root = repo_root or Path(__file__).resolve().parents[3]

    def is_available(self) -> bool:
        if not self._docker_bin:
            return False
        try:
            proc = subprocess.run(
                [self._docker_bin, "info", "--format", "{{.ServerVersion}}"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            return proc.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def ensure_image(self) -> None:
        if not self._docker_bin:
            raise RuntimeError(
                "Docker binary not found. Install/start Docker Desktop or use LocalMockSandbox."
            )

        inspect = subprocess.run(
            [self._docker_bin, "image", "inspect", self.config.image],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if inspect.returncode == 0:
            return
        if not self.config.auto_build_image:
            raise RuntimeError(
                f"Docker image '{self.config.image}' not found and auto_build_image=False."
            )

        dockerfile_path = Path(self.config.dockerfile)
        if not dockerfile_path.is_absolute():
            dockerfile_path = self._repo_root / dockerfile_path
        if not dockerfile_path.exists():
            raise FileNotFoundError(f"Sandbox Dockerfile not found at {dockerfile_path}")

        build = subprocess.run(
            [
                self._docker_bin,
                "build",
                "-f",
                str(dockerfile_path),
                "-t",
                self.config.image,
                str(dockerfile_path.parent),
            ],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if build.returncode != 0:
            raise RuntimeError(
                f"Failed to build sandbox image '{self.config.image}':\n{build.stderr or build.stdout}"
            )

    def run(
        self,
        command: str,
        *,
        workspace_path: str | None = None,
        patch: str = "",
        timeout_seconds: int | None = None,
    ) -> SandboxExecutionResult:
        if not self._docker_bin:
            return SandboxExecutionResult(
                command=command,
                exit_code=127,
                stderr="Docker binary is not available on this host.",
                backend=self.backend_name,
            )

        self.ensure_image()
        timeout = timeout_seconds or self.config.default_timeout_seconds
        ephemeral_repo: Path | None = None
        started = time.perf_counter()

        try:
            docker_cmd = [
                self._docker_bin,
                "run",
                "--rm",
                "--network=none",
                "--read-only",
                "--tmpfs",
                f"/tmp:rw,nosuid,size={self.config.tmpfs_size}",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                f"--memory={self.config.memory_limit}",
                f"--cpus={self.config.cpu_limit}",
                f"--pids-limit={self.config.pids_limit}",
                "-e",
                "PYTHONPATH=/workspace",
                "-w",
                "/workspace",
            ]

            for key, val in self.config.extra_env.items():
                docker_cmd.extend(["-e", f"{key}={val}"])

            if workspace_path:
                ephemeral_repo = create_ephemeral_workspace(workspace_path, patch=patch)
                docker_cmd.extend(["-v", f"{ephemeral_repo}:/workspace:rw"])

            docker_cmd.extend([self.config.image, "sh", "-lc", command])

            proc = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            elapsed = time.perf_counter() - started
            stdout, trunc_out = _truncate(proc.stdout, self.config.max_output_bytes)
            stderr, trunc_err = _truncate(proc.stderr, self.config.max_output_bytes)
            return SandboxExecutionResult(
                command=command,
                exit_code=proc.returncode,
                stdout=stdout,
                stderr=stderr,
                timed_out=False,
                duration_seconds=round(elapsed, 4),
                backend=self.backend_name,
                truncated=trunc_out or trunc_err,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.perf_counter() - started
            out_raw = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            err_raw = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )
            stdout, _ = _truncate(out_raw, self.config.max_output_bytes)
            stderr, _ = _truncate(
                err_raw + f"\nCommand timed out after {timeout}s.", self.config.max_output_bytes
            )
            return SandboxExecutionResult(
                command=command,
                exit_code=124,
                stdout=stdout,
                stderr=stderr,
                timed_out=True,
                duration_seconds=round(elapsed, 4),
                backend=self.backend_name,
                truncated=True,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - started
            return SandboxExecutionResult(
                command=command,
                exit_code=1,
                stderr=f"Sandbox setup error: {exc}",
                duration_seconds=round(elapsed, 4),
                backend=self.backend_name,
            )
        finally:
            if ephemeral_repo is not None:
                cleanup_ephemeral_workspace(ephemeral_repo)


def _truncate(text: str, max_bytes: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text, False
    return encoded[:max_bytes].decode("utf-8", errors="replace") + "\n... [truncated]", True
