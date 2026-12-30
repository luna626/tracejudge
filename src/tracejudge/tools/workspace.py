"""Static workspace graph, bounded file reading, diff inspection, and code search."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from tracejudge.sandbox.patching import cleanup_ephemeral_workspace, create_ephemeral_workspace

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "node_modules", ".mypy_cache"}


class WorkspaceInspector:
    """Read-only inspector over a patched ephemeral workspace (or diff-only fallback)."""

    def __init__(self, workspace_path: str | None = None, model_patch: str = "") -> None:
        self.original_workspace_path = workspace_path
        self.model_patch = model_patch or ""
        self._ephemeral_repo: Path | None = None
        self.patch_error: str | None = None

        if workspace_path:
            try:
                self._ephemeral_repo = create_ephemeral_workspace(
                    workspace_path, patch=self.model_patch
                )
            except Exception as exc:
                self.patch_error = str(exc)
                # Fall back to unpatched copy so the judge can still inspect files and see the error.
                self._ephemeral_repo = create_ephemeral_workspace(workspace_path, patch="")

    def close(self) -> None:
        if self._ephemeral_repo is not None:
            cleanup_ephemeral_workspace(self._ephemeral_repo)
            self._ephemeral_repo = None

    @property
    def root(self) -> Path | None:
        return self._ephemeral_repo

    def get_workspace_map(self, max_files: int = 80) -> str:
        """Build a concise structural map (files + Python AST symbols/imports)."""
        if self._ephemeral_repo is None:
            files = self.diff_touched_files()
            if not files:
                return "No local workspace mounted and model_patch is empty."
            return "Diff-only workspace (no local checkout mounted). Touched files:\n" + "\n".join(
                f"  - {f}" for f in files
            )

        lines: list[str] = []
        if self.patch_error:
            lines.append(f"[WARNING] Applying model_patch failed: {self.patch_error}")

        files = self._iter_files()[:max_files]
        lines.append(f"Workspace files ({len(files)} shown):")
        for rel in files:
            full = self._ephemeral_repo / rel
            if full.suffix == ".py":
                summary = _summarize_python_ast(full)
                lines.append(f"  - {rel}{summary}")
            else:
                lines.append(f"  - {rel}")
        return "\n".join(lines)

    def list_relative_files(self, max_files: int = 40) -> list[str]:
        """Return sorted relative file paths in the workspace (or diff-touched files)."""
        if self._ephemeral_repo is None:
            return self.diff_touched_files()[:max_files]
        return [str(rel) for rel in self._iter_files()[:max_files]]

    def read_file_slice(self, rel_path: str, start_line: int = 1, end_line: int = 120) -> str:
        """Read a bounded 1-indexed line slice from a workspace file with safe path normalization."""
        if self._ephemeral_repo is None:
            return f"No local workspace mounted; cannot read '{rel_path}'. Use read_diff instead."

        target, resolved_rel, note = self._resolve_existing_file(rel_path)
        if target is None:
            available = self.list_relative_files(max_files=25)
            hint = f" Available workspace files: {', '.join(available)}" if available else ""
            return f"File not found: {rel_path}.{hint}"

        start = max(1, start_line)
        end = max(start, min(end_line, start + 250))
        all_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        selected = all_lines[start - 1 : end]
        numbered = [f"{idx:4d} | {line}" for idx, line in enumerate(selected, start=start)]
        header = (
            f"File: {resolved_rel} (lines {start}-{min(end, len(all_lines))} of {len(all_lines)})"
        )
        if note:
            header += f" [{note}]"
        return header + "\n" + "\n".join(numbered)

    def _resolve_existing_file(self, rel_path: str) -> tuple[Path | None, str, str]:
        """Resolve `rel_path` safely, stripping common prefixes and unambiguous repo prefixes."""
        assert self._ephemeral_repo is not None
        cleaned = rel_path.strip()

        # Strip common container / diff prefixes without allowing parent traversal.
        for prefix in ("/workspace/", "workspace/", "./", "a/", "b/"):
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :]

        target = self._safe_resolve(cleaned)
        if target.exists() and target.is_file():
            norm_rel = str(target.relative_to(self._ephemeral_repo.resolve()))
            note = f"normalized from '{rel_path}'" if norm_rel != rel_path else ""
            return target, norm_rel, note

        # If model accidentally prefixed a repo/directory name (e.g. "repo_name/foo.py"),
        # resolve when exactly one workspace file matches as a clean path suffix.
        parts = [p for p in Path(cleaned).parts if p not in ("", ".")]
        if len(parts) >= 2:
            all_rels = [str(p) for p in self._iter_files()]
            for drop in range(1, len(parts)):
                candidate_suffix = "/".join(parts[drop:])
                matches = [r for r in all_rels if r == candidate_suffix]
                if len(matches) == 1:
                    matched_path = self._safe_resolve(matches[0])
                    return matched_path, matches[0], f"resolved suffix from '{rel_path}'"

        return None, rel_path, ""

    def search_code(self, pattern: str, max_matches: int = 30) -> str:
        """Regex/substring search across workspace files (or across model_patch if diff-only)."""
        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error:
            regex = re.compile(re.escape(pattern), re.IGNORECASE)

        matches: list[str] = []
        if self._ephemeral_repo is None:
            for idx, line in enumerate(self.model_patch.splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"model_patch:{idx}: {line}")
                    if len(matches) >= max_matches:
                        break
            return "\n".join(matches) if matches else f"No matches for '{pattern}' in model_patch."

        for rel in self._iter_files():
            full = self._ephemeral_repo / rel
            try:
                text = full.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for idx, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"{rel}:{idx}: {line.strip()}")
                    if len(matches) >= max_matches:
                        return "\n".join(matches)
        return "\n".join(matches) if matches else f"No matches for '{pattern}' in workspace."

    def read_diff(self, max_chars: int = 12_000) -> str:
        """Return the agent's unified diff, prioritizing modified source files over scratch files."""
        return format_prioritized_diff(self.model_patch, max_chars=max_chars)

    def diff_touched_files(self) -> list[str]:
        files: list[str] = []
        for line in self.model_patch.splitlines():
            if line.startswith("+++ "):
                path = line[4:].strip().split("\t")[0]
                if path.startswith("b/"):
                    path = path[2:]
                if path != "/dev/null" and path not in files:
                    files.append(path)
        return files

    def _iter_files(self) -> list[Path]:
        if self._ephemeral_repo is None:
            return []
        collected: list[Path] = []
        for path in sorted(self._ephemeral_repo.rglob("*")):
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if path.is_file():
                collected.append(path.relative_to(self._ephemeral_repo))
        return collected

    def _safe_resolve(self, rel_path: str) -> Path:
        assert self._ephemeral_repo is not None
        root = self._ephemeral_repo.resolve()
        candidate = (root / rel_path).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError(f"Path traversal blocked: {rel_path}")
        return candidate


def _summarize_python_ast(path: Path) -> str:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError as exc:
        return f" [SyntaxError L{exc.lineno}]"

    classes: list[str] = []
    funcs: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = [
                n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            suffix = f"({', '.join(methods[:5])})" if methods else ""
            classes.append(f"{node.name}{suffix}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.append(node.name)

    parts: list[str] = []
    if classes:
        parts.append("classes=" + ", ".join(classes[:6]))
    if funcs:
        parts.append("defs=" + ", ".join(funcs[:8]))
    return f" [{'; '.join(parts)}]" if parts else ""


_SCRATCH_PATH_MARKERS: tuple[str, ...] = (
    ".openhands/",
    "tasks.md",
    "debug_",
    "reproduce_",
    "comprehensive_test",
    "exact_issue",
    "investigate_",
    "final_verification",
    "simple_test",
    "simple_path_test",
    "test_fix.py",
)


def format_prioritized_diff(patch: str, max_chars: int = 12_000) -> str:
    """Format a bounded unified diff placing modified source/test files ahead of scratch files."""
    if not patch or not patch.strip():
        return "(empty diff)"

    sections = _split_diff_sections(patch)
    if len(sections) <= 1:
        if len(patch) <= max_chars:
            return patch
        return patch[:max_chars] + "\n... [diff truncated]"

    ranked: list[tuple[int, int, str, bool, str]] = []
    modified_files: list[str] = []
    new_files: list[str] = []

    for idx, sec in enumerate(sections):
        path, is_new = _parse_section_meta(sec)
        if is_new:
            new_files.append(path)
        else:
            modified_files.append(path)

        lower = path.lower()
        is_scratch = any(marker in lower for marker in _SCRATCH_PATH_MARKERS) or (
            is_new and lower.endswith(".md") and "/" not in lower
        )
        if not is_new and not is_scratch:
            tier = 0  # Modified tracked source/test files first
        elif is_new and not is_scratch:
            tier = 1  # New real source/test files second
        else:
            tier = 2  # Untracked scratch/debug/checklist files last
        ranked.append((tier, idx, path, is_new, sec))

    ranked.sort(key=lambda item: (item[0], item[1]))
    header = (
        f"[Diff summary: {len(sections)} file(s), {len(patch)} chars | "
        f"modified={modified_files[:12]} | new={new_files[:12]}]\n"
    )

    out_parts: list[str] = [header]
    used = len(header)
    omitted_files: list[str] = []

    for _tier, _idx, path, _is_new, sec in ranked:
        if used + len(sec) <= max_chars:
            out_parts.append(sec)
            used += len(sec)
        elif len(out_parts) == 1:
            # First (highest-priority) section alone exceeds budget: include bounded prefix.
            remaining = max(200, max_chars - used)
            out_parts.append(sec[:remaining] + "\n... [file diff truncated]\n")
            used = max_chars
        else:
            omitted_files.append(path)

    if omitted_files:
        out_parts.append(
            f"\n... [{len(omitted_files)} lower-priority file(s) truncated: {', '.join(omitted_files[:10])}]"
        )
    return "".join(out_parts)


def _split_diff_sections(patch: str) -> list[str]:
    lines = patch.splitlines(keepends=True)
    sections: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.startswith("diff --git ") and current:
            sections.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append(current)
    return ["".join(sec) for sec in sections]


def _parse_section_meta(section: str) -> tuple[str, bool]:
    is_new = False
    path = "unknown"
    for line in section.splitlines():
        if line.startswith("--- /dev/null") or line.startswith("new file mode"):
            is_new = True
        elif line.startswith("+++ "):
            raw = line[4:].strip().split("\t")[0]
            if raw.startswith("b/"):
                raw = raw[2:]
            if raw != "/dev/null":
                path = raw
                break
        elif line.startswith("diff --git "):
            parts = line.strip().split()
            if len(parts) >= 4:
                path = parts[3][2:] if parts[3].startswith("b/") else parts[3]
    return path, is_new
