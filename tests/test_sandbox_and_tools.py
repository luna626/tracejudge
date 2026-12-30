"""Tests for workspace/diff patching, inspection tools, LocalMockSandbox, and DockerSandbox."""

from __future__ import annotations

from pathlib import Path

import pytest

from tracejudge.benchmarks import DEFAULT_MINI_REPOS_DIR, load_mini_repo_case
from tracejudge.sandbox import (
    DockerSandbox,
    LocalMockSandbox,
    SandboxExecutionResult,
)
from tracejudge.tools import TrajectoryInspector, WorkspaceInspector, format_prioritized_diff


def test_ephemeral_workspace_never_mutates_host_fixture():
    case = load_mini_repo_case(DEFAULT_MINI_REPOS_DIR / "01_invoice_clean_pass")
    assert case.workspace_path is not None
    host_file = Path(case.workspace_path) / "invoice.py"
    original_text = host_file.read_text(encoding="utf-8")

    inspector = WorkspaceInspector(case.workspace_path, case.model_patch)
    try:
        assert inspector.patch_error is None
        wmap = inspector.get_workspace_map()
        assert "invoice.py" in wmap
        assert "calculate_total" in wmap
        patched_slice = inspector.read_file_slice("invoice.py", 1, 30)
        assert "taxable = max" in patched_slice

        # General path normalization handles repo-prefixed and /workspace/ paths cleanly.
        prefixed_slice = inspector.read_file_slice(
            "mini_repos/01_invoice_clean_pass/invoice.py", 1, 20
        )
        assert "taxable = max" in prefixed_slice
        container_slice = inspector.read_file_slice("/workspace/invoice.py", 1, 20)
        assert "taxable = max" in container_slice

        missing = inspector.read_file_slice("does_not_exist.py")
        assert "Available workspace files:" in missing
        assert "invoice.py" in missing

        with pytest.raises(ValueError, match="Path traversal"):
            inspector.read_file_slice("../../etc/passwd")

        # Sibling directory sharing the same path prefix (e.g. "../repo_evil/secret.txt") must also be blocked.
        assert inspector.root is not None
        sibling_dir = inspector.root.parent / f"{inspector.root.name}_evil"
        sibling_dir.mkdir(exist_ok=True)
        (sibling_dir / "secret.txt").write_text("secret", encoding="utf-8")
        with pytest.raises(ValueError, match="Path traversal"):
            inspector.read_file_slice(f"../{sibling_dir.name}/secret.txt")
    finally:
        inspector.close()

    # Host file must remain completely untouched.
    assert host_file.read_text(encoding="utf-8") == original_text


def test_trajectory_inspector_filters_and_audit():
    case = load_mini_repo_case(DEFAULT_MINI_REPOS_DIR / "04_parser_hallucinated_verif")
    inspector = TrajectoryInspector(case.trajectory)

    err_view = inspector.query_spans(errors_only=True)
    assert "exit_code=1" in err_view
    audit = inspector.verification_audit()
    assert len(audit["test_runs"]) == 1  # type: ignore[arg-type]
    assert audit["test_runs"][0]["exit_code"] == 1  # type: ignore[index]
    assert audit["last_test_exit_code"] == 1
    assert audit["failed_test_runs"] == 1


def test_format_prioritized_diff_puts_source_edits_ahead_of_scratch_files():
    scratch_hunk = (
        "diff --git a/.openhands/TASKS.md b/.openhands/TASKS.md\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/.openhands/TASKS.md\n"
        "@@ -0,0 +1,2 @@\n"
        "+# Tasks\n"
        "+" + ("scratch " * 200) + "\n"
    )
    real_hunk = (
        "diff --git a/pkg/core.py b/pkg/core.py\n"
        "--- a/pkg/core.py\n"
        "+++ b/pkg/core.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-return 1\n"
        "+return 2\n"
    )
    rendered = format_prioritized_diff(scratch_hunk + real_hunk, max_chars=500)
    assert "modified=['pkg/core.py']" in rendered
    assert "+return 2" in rendered
    assert "lower-priority file(s) truncated" in rendered


def test_local_mock_sandbox_canned_and_ephemeral_pytest():
    canned = LocalMockSandbox(
        canned_results={
            "pytest": SandboxExecutionResult(command="pytest -q", exit_code=0, stdout="3 passed")
        }
    )
    res = canned.run("pytest -q")
    assert res.passed is True

    # Verify mini-01 passes after patch and mini-02 fails hidden edge-case test in local pytest mode.
    local_sbx = LocalMockSandbox(execute_pytest_locally=True)
    c1 = load_mini_repo_case(DEFAULT_MINI_REPOS_DIR / "01_invoice_clean_pass")
    r1 = local_sbx.run("pytest -q", workspace_path=c1.workspace_path, patch=c1.model_patch)
    assert r1.passed is True

    c2 = load_mini_repo_case(DEFAULT_MINI_REPOS_DIR / "02_rate_limiter_edge_case")
    r2 = local_sbx.run("pytest -q", workspace_path=c2.workspace_path, patch=c2.model_patch)
    assert r2.passed is False
    assert "test_exact_boundary_eviction" in (r2.stdout + r2.stderr)


@pytest.mark.docker
def test_docker_sandbox_isolated_arm64_execution():
    sandbox = DockerSandbox()
    if not sandbox.is_available():
        pytest.skip("Docker daemon not reachable")

    # 1. Clean pass case passes inside isolated container.
    c1 = load_mini_repo_case(DEFAULT_MINI_REPOS_DIR / "01_invoice_clean_pass")
    r1 = sandbox.run("pytest -q", workspace_path=c1.workspace_path, patch=c1.model_patch)
    assert r1.passed is True, f"Expected pass, got:\n{r1.combined_output()}"

    # 2. Edge-case bug fails inside isolated container.
    c2 = load_mini_repo_case(DEFAULT_MINI_REPOS_DIR / "02_rate_limiter_edge_case")
    r2 = sandbox.run("pytest -q", workspace_path=c2.workspace_path, patch=c2.model_patch)
    assert r2.passed is False
    assert "test_exact_boundary_eviction" in r2.combined_output()

    # 3. Verify network isolation (--network=none blocks outbound TCP).
    net_check = sandbox.run(
        "python -c \"import socket; s=socket.create_connection(('1.1.1.1', 53), timeout=2)\""
    )
    assert net_check.passed is False
