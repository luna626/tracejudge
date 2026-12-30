"""Isolated sandbox backends (Docker and deterministic local mock)."""

from tracejudge.sandbox.base import SandboxBackend, SandboxExecutionResult
from tracejudge.sandbox.docker_sandbox import (
    DockerSandbox,
    DockerSandboxConfig,
    resolve_docker_binary,
)
from tracejudge.sandbox.mock_sandbox import LocalMockSandbox
from tracejudge.sandbox.patching import (
    PatchApplyError,
    apply_unified_diff,
    cleanup_ephemeral_workspace,
    create_ephemeral_workspace,
)

__all__ = [
    "DockerSandbox",
    "DockerSandboxConfig",
    "LocalMockSandbox",
    "PatchApplyError",
    "SandboxBackend",
    "SandboxExecutionResult",
    "apply_unified_diff",
    "cleanup_ephemeral_workspace",
    "create_ephemeral_workspace",
    "resolve_docker_binary",
]
