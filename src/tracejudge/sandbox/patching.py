"""Ephemeral workspace copying and unified-diff application without mutating host files."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class PatchApplyError(RuntimeError):
    """Raised when a unified diff cannot be cleanly applied to an ephemeral workspace."""


def create_ephemeral_workspace(workspace_path: str, patch: str = "") -> Path:
    """Copy `workspace_path` to a fresh temp directory and optionally apply `patch`."""
    src = Path(workspace_path).resolve()
    if not src.exists() or not src.is_dir():
        raise FileNotFoundError(f"Workspace directory not found: {src}")

    tmp_root = Path(os.path.realpath(tempfile.mkdtemp(prefix="tracejudge_ws_")))
    dst = tmp_root / "repo"
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", ".venv", "*.pyc"),
    )

    if patch and patch.strip():
        apply_unified_diff(dst, patch)

    return dst


def cleanup_ephemeral_workspace(repo_dir: Path) -> None:
    """Remove the parent temporary directory created by `create_ephemeral_workspace`."""
    parent = repo_dir.parent
    if parent.name.startswith("tracejudge_ws_") and parent.exists():
        shutil.rmtree(parent, ignore_errors=True)


def apply_unified_diff(repo_dir: Path, patch: str) -> None:
    """Apply a unified diff to `repo_dir` via `patch`, falling back to a pure-Python applier."""
    patch_text = patch if patch.endswith("\n") else patch + "\n"

    # Try system `patch -p1` first when available (handles standard git diffs reliably).
    patch_bin = shutil.which("patch")
    if patch_bin:
        existing_origs = set(repo_dir.rglob("*.orig"))
        proc = subprocess.run(
            [patch_bin, "-p1", "--batch", "--forward", "--silent"],
            input=patch_text,
            text=True,
            cwd=str(repo_dir),
            capture_output=True,
            timeout=15,
            check=False,
        )
        for orig_file in set(repo_dir.rglob("*.orig")) - existing_origs:
            orig_file.unlink(missing_ok=True)
        if proc.returncode == 0:
            return

    # Fallback: clean first-principles unified diff applier for standard multi-file patches.
    _apply_unified_diff_python(repo_dir, patch_text)


def _apply_unified_diff_python(repo_dir: Path, patch_text: str) -> None:
    lines = patch_text.splitlines(keepends=True)
    i = 0
    n = len(lines)
    applied_any = False

    while i < n:
        line = lines[i]
        if line.startswith("--- "):
            old_path = _strip_diff_prefix(line[4:].strip().split("\t")[0])
            i += 1
            if i >= n or not lines[i].startswith("+++ "):
                raise PatchApplyError("Malformed unified diff: missing '+++' header")
            new_path = _strip_diff_prefix(lines[i][4:].strip().split("\t")[0])
            i += 1

            hunks: list[tuple[int, int, list[str]]] = []
            while i < n and lines[i].startswith("@@ "):
                m = _HUNK_HEADER_RE.match(lines[i])
                if not m:
                    raise PatchApplyError(f"Malformed hunk header: {lines[i]!r}")
                old_start = int(m.group(1))
                old_count = int(m.group(2) or "1")
                i += 1
                hunk_lines: list[str] = []
                while i < n and not lines[i].startswith(("@@ ", "--- ", "diff --git ")):
                    if lines[i].startswith("\\ No newline"):
                        i += 1
                        continue
                    hunk_lines.append(lines[i])
                    i += 1
                hunks.append((old_start, old_count, hunk_lines))

            _apply_file_hunks(repo_dir, old_path, new_path, hunks)
            applied_any = True
        else:
            i += 1

    if not applied_any:
        raise PatchApplyError("No file hunks found in unified diff")


def _strip_diff_prefix(path_str: str) -> str:
    if path_str == "/dev/null":
        return path_str
    if path_str.startswith(("a/", "b/")):
        return path_str[2:]
    return path_str


def _apply_file_hunks(
    repo_dir: Path,
    old_path: str,
    new_path: str,
    hunks: list[tuple[int, int, list[str]]],
) -> None:
    root = repo_dir.resolve()
    if new_path == "/dev/null":
        target = (root / old_path).resolve()
        if target.exists() and target.is_relative_to(root):
            target.unlink()
        return

    target = (root / new_path).resolve()
    if not target.is_relative_to(root):
        raise PatchApplyError(f"Refusing to patch path outside workspace: {new_path}")

    original_lines = (
        target.read_text(encoding="utf-8").splitlines(keepends=True) if target.exists() else []
    )
    result: list[str] = []
    cursor = 0

    for old_start, _old_count, hunk_lines in hunks:
        target_idx = max(0, old_start - 1)
        result.extend(original_lines[cursor:target_idx])
        cursor = target_idx

        for hl in hunk_lines:
            if not hl:
                continue
            prefix, body = hl[0], hl[1:]
            if prefix == " ":
                result.append(original_lines[cursor] if cursor < len(original_lines) else body)
                cursor += 1
            elif prefix == "-":
                cursor += 1
            elif prefix == "+":
                result.append(body)

    result.extend(original_lines[cursor:])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(result), encoding="utf-8")
