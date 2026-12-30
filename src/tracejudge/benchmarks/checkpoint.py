"""Atomic JSONL checkpoint and resume store for long-running benchmark sweeps."""

from __future__ import annotations

from pathlib import Path

from tracejudge.schemas.verdict import EvaluationReport


class CheckpointStore:
    """Append-only JSONL store keyed by `(instance_id, judge_type)` for crash-safe resume."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load_reports(self) -> list[EvaluationReport]:
        """Load all valid reports from the JSONL file (deduplicated, latest wins)."""
        if not self.path.exists():
            return []
        by_key: dict[tuple[str, str], EvaluationReport] = {}
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    report = EvaluationReport.model_validate_json(stripped)
                    by_key[(report.instance_id, report.judge_type)] = report
                except Exception:
                    # Skip truncated trailing line if a previous run crashed mid-write.
                    continue
        return list(by_key.values())

    def completed_keys(self) -> set[tuple[str, str]]:
        return {(r.instance_id, r.judge_type) for r in self.load_reports()}

    def append(self, report: EvaluationReport) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = report.model_dump_json() + "\n"
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
