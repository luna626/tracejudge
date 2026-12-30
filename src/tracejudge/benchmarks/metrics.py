"""Apples-to-apples task-level and requirement-level benchmark comparison metrics."""

from __future__ import annotations

from itertools import combinations
from statistics import mean, median

from pydantic import BaseModel, Field

from tracejudge.llm.pricing import resolve_token_rates_usd
from tracejudge.schemas.verdict import EvaluationReport


class JudgeMetricsSummary(BaseModel):
    judge_type: str
    model: str
    total_evaluated: int
    labeled_count: int
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    alignment_accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    false_pass_rate: float | None = Field(
        default=None,
        description="FP / (FP + TN): fraction of truly unresolved cases wrongly graded PASS.",
    )
    cohens_kappa: float | None = None
    gt_leaf_labeled_count: int = 0
    gt_leaf_accuracy: float | None = None
    gt_leaf_false_pass_rate: float | None = Field(
        default=None,
        description="Fraction of ground-truth FAIL leaf requirements wrongly graded PASS.",
    )
    mean_overall_score: float = 0.0
    mean_latency_seconds: float = 0.0
    median_latency_seconds: float = 0.0
    mean_llm_calls: float = 0.0
    mean_total_tokens: float = 0.0
    mean_reasoning_tokens: float = 0.0
    mean_tool_calls: float = 0.0
    mean_sandbox_calls: float = 0.0
    total_cost_usd: float = 0.0
    pricing_source: str = "reference_estimate"


class PairwiseRequirementMetrics(BaseModel):
    """Fine-grained leaf-requirement agreement between two judges on shared instances."""

    judge_a: str
    judge_b: str
    shared_instances: int
    shared_leaf_requirements: int
    leaf_status_agreement: float | None = None
    leaf_score_mae: float | None = None
    overall_score_mae: float | None = None
    failure_mode_agreement: float | None = None


class RequirementDisagreement(BaseModel):
    instance_id: str
    requirement_id: str
    ground_truth_resolved: bool | None = None
    statuses: dict[str, str]
    scores: dict[str, float]
    failure_modes: dict[str, str]


class ComparisonReport(BaseModel):
    judges: list[JudgeMetricsSummary]
    pairwise_requirement_metrics: PairwiseRequirementMetrics | None = None
    pairwise_comparisons: list[PairwiseRequirementMetrics] = Field(default_factory=list)
    per_instance_disagreements: list[dict[str, object]] = Field(default_factory=list)
    per_requirement_disagreements: list[RequirementDisagreement] = Field(default_factory=list)


def compute_judge_summary(judge_type: str, reports: list[EvaluationReport]) -> JudgeMetricsSummary:
    model = reports[0].model if reports else "unknown"
    labeled = [r for r in reports if r.ground_truth_resolved is not None]

    tp = sum(1 for r in labeled if r.passed and r.ground_truth_resolved is True)
    fp = sum(1 for r in labeled if r.passed and r.ground_truth_resolved is False)
    tn = sum(1 for r in labeled if not r.passed and r.ground_truth_resolved is False)
    fn = sum(1 for r in labeled if not r.passed and r.ground_truth_resolved is True)

    n = len(labeled)
    accuracy = round((tp + tn) / n, 4) if n else None
    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else (1.0 if n and fp == 0 else None)
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if precision is not None and recall is not None and (precision + recall) > 0
        else (0.0 if n else None)
    )
    fpr = round(fp / (fp + tn), 4) if (fp + tn) > 0 else None
    kappa = _cohens_kappa(tp, fp, tn, fn)

    # Ground-truth requirement-level scoring when expected_requirement_statuses is present.
    leaf_gt_total = 0
    leaf_gt_correct = 0
    leaf_gt_neg = 0
    leaf_gt_fp = 0
    for rep in reports:
        expected_map = rep.metadata.get("expected_requirement_statuses")
        if not isinstance(expected_map, dict) or not expected_map:
            continue
        verdicts_by_id = {v.requirement_id: v for v in rep.requirement_verdicts if v.is_leaf}
        for req_id, exp_status in expected_map.items():
            if req_id not in verdicts_by_id:
                continue
            actual = verdicts_by_id[req_id].status.value
            expected = str(exp_status).lower()
            leaf_gt_total += 1
            if actual == expected:
                leaf_gt_correct += 1
            if expected == "fail":
                leaf_gt_neg += 1
                if actual == "pass":
                    leaf_gt_fp += 1

    gt_leaf_acc = round(leaf_gt_correct / leaf_gt_total, 4) if leaf_gt_total else None
    gt_leaf_fpr = round(leaf_gt_fp / leaf_gt_neg, 4) if leaf_gt_neg else None

    scores = [r.overall_score for r in reports] or [0.0]
    latencies = [r.usage.latency_seconds for r in reports] or [0.0]
    llm_calls = [r.usage.llm_calls for r in reports] or [0]
    tokens = [r.usage.total_tokens for r in reports] or [0]
    reasoning_tokens = [r.usage.reasoning_tokens for r in reports] or [0]
    tool_calls = [r.usage.tool_calls for r in reports] or [0]
    sandbox_calls = [r.usage.sandbox_calls for r in reports] or [0]
    total_cost = round(sum(r.usage.estimated_cost_usd for r in reports), 6)
    _, _, pricing_source = resolve_token_rates_usd(model)

    return JudgeMetricsSummary(
        judge_type=judge_type,
        model=model,
        total_evaluated=len(reports),
        labeled_count=n,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        alignment_accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        false_pass_rate=fpr,
        cohens_kappa=kappa,
        gt_leaf_labeled_count=leaf_gt_total,
        gt_leaf_accuracy=gt_leaf_acc,
        gt_leaf_false_pass_rate=gt_leaf_fpr,
        mean_overall_score=round(mean(scores), 4),
        mean_latency_seconds=round(mean(latencies), 4),
        median_latency_seconds=round(median(latencies), 4),
        mean_llm_calls=round(mean(llm_calls), 2),
        mean_total_tokens=round(mean(tokens), 1),
        mean_reasoning_tokens=round(mean(reasoning_tokens), 1),
        mean_tool_calls=round(mean(tool_calls), 2),
        mean_sandbox_calls=round(mean(sandbox_calls), 2),
        total_cost_usd=total_cost,
        pricing_source=pricing_source,
    )


def compute_comparison(reports: list[EvaluationReport]) -> ComparisonReport:
    """Compute task-level AND fine-grained requirement-level side-by-side metrics."""
    by_judge: dict[str, list[EvaluationReport]] = {}
    by_instance: dict[str, dict[str, EvaluationReport]] = {}

    for report in reports:
        by_judge.setdefault(report.judge_type, []).append(report)
        by_instance.setdefault(report.instance_id, {})[report.judge_type] = report

    summaries = [
        compute_judge_summary(jtype, jreports) for jtype, jreports in sorted(by_judge.items())
    ]

    disagreements: list[dict[str, object]] = []
    req_disagreements: list[RequirementDisagreement] = []
    for inst_id, judge_map in sorted(by_instance.items()):
        if len(judge_map) < 2:
            continue
        verdicts = {jt: rep.passed for jt, rep in judge_map.items()}
        scores = {jt: rep.overall_score for jt, rep in judge_map.items()}
        sample_rep = next(iter(judge_map.values()))
        if len(set(verdicts.values())) > 1 or (max(scores.values()) - min(scores.values()) >= 0.15):
            disagreements.append(
                {
                    "instance_id": inst_id,
                    "ground_truth_resolved": sample_rep.ground_truth_resolved,
                    "verdicts": verdicts,
                    "scores": scores,
                }
            )

        # Fine-grained leaf-requirement comparison across judges.
        leaf_maps = {
            jt: {v.requirement_id: v for v in rep.requirement_verdicts if v.is_leaf}
            for jt, rep in judge_map.items()
        }
        shared_req_ids = sorted(set.intersection(*(set(m.keys()) for m in leaf_maps.values())))
        for req_id in shared_req_ids:
            statuses = {jt: leaf_maps[jt][req_id].status.value for jt in sorted(judge_map)}
            req_scores = {jt: leaf_maps[jt][req_id].score for jt in sorted(judge_map)}
            fms = {jt: leaf_maps[jt][req_id].failure_mode.value for jt in sorted(judge_map)}
            if (
                len(set(statuses.values())) > 1
                or (max(req_scores.values()) - min(req_scores.values()) >= 0.1)
                or len(set(fms.values())) > 1
            ):
                req_disagreements.append(
                    RequirementDisagreement(
                        instance_id=inst_id,
                        requirement_id=req_id,
                        ground_truth_resolved=sample_rep.ground_truth_resolved,
                        statuses=statuses,
                        scores=req_scores,
                        failure_modes=fms,
                    )
                )

    judge_types = sorted(by_judge.keys())
    all_pairs: list[PairwiseRequirementMetrics] = []
    for ja, jb in combinations(judge_types, 2):
        pw = _compute_pairwise_requirement_metrics(by_instance, [ja, jb])
        if pw is not None:
            all_pairs.append(pw)
    return ComparisonReport(
        judges=summaries,
        pairwise_requirement_metrics=all_pairs[0] if all_pairs else None,
        pairwise_comparisons=all_pairs,
        per_instance_disagreements=disagreements,
        per_requirement_disagreements=req_disagreements,
    )


def _compute_pairwise_requirement_metrics(
    by_instance: dict[str, dict[str, EvaluationReport]],
    judge_types: list[str],
) -> PairwiseRequirementMetrics | None:
    if len(judge_types) < 2:
        return None
    ja, jb = judge_types[0], judge_types[1]
    shared_inst = [(jm[ja], jm[jb]) for jm in by_instance.values() if ja in jm and jb in jm]
    if not shared_inst:
        return None

    overall_deltas: list[float] = []
    leaf_deltas: list[float] = []
    status_matches = 0
    fm_matches = 0
    total_leaves = 0

    for rep_a, rep_b in shared_inst:
        overall_deltas.append(abs(rep_a.overall_score - rep_b.overall_score))
        leaves_a = {v.requirement_id: v for v in rep_a.requirement_verdicts if v.is_leaf}
        leaves_b = {v.requirement_id: v for v in rep_b.requirement_verdicts if v.is_leaf}
        for req_id in set(leaves_a).intersection(leaves_b):
            va, vb = leaves_a[req_id], leaves_b[req_id]
            total_leaves += 1
            leaf_deltas.append(abs(va.score - vb.score))
            if va.status == vb.status:
                status_matches += 1
            if va.failure_mode == vb.failure_mode:
                fm_matches += 1

    return PairwiseRequirementMetrics(
        judge_a=ja,
        judge_b=jb,
        shared_instances=len(shared_inst),
        shared_leaf_requirements=total_leaves,
        leaf_status_agreement=round(status_matches / total_leaves, 4) if total_leaves else None,
        leaf_score_mae=round(mean(leaf_deltas), 4) if leaf_deltas else None,
        overall_score_mae=round(mean(overall_deltas), 4) if overall_deltas else None,
        failure_mode_agreement=round(fm_matches / total_leaves, 4) if total_leaves else None,
    )


def render_markdown_comparison(report: ComparisonReport) -> str:
    """Format a ComparisonReport with both task-level and requirement-level sections."""
    lines = [
        "# TraceJudge Benchmark Comparison",
        "",
        "## Task-Level Summary",
        "",
        "| Judge | Model | N | Alignment | False-Pass Rate (FPR) | F1 | Cohen's κ | GT Leaf Acc | GT Leaf FPR | Mean Score | Mean Latency (s) | Mean LLM Calls | Mean Tokens | Mean Sandbox Calls | Est. Ref. Cost ($) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report.judges:
        lines.append(
            f"| `{s.judge_type}` | `{s.model}` | {s.total_evaluated} | "
            f"{_fmt_pct(s.alignment_accuracy)} | {_fmt_pct(s.false_pass_rate)} | "
            f"{_fmt_float(s.f1)} | {_fmt_float(s.cohens_kappa)} | "
            f"{_fmt_pct(s.gt_leaf_accuracy)} | {_fmt_pct(s.gt_leaf_false_pass_rate)} | "
            f"{s.mean_overall_score:.2f} | {s.mean_latency_seconds:.2f} | "
            f"{s.mean_llm_calls:.1f} | {s.mean_total_tokens:.0f} | "
            f"{s.mean_sandbox_calls:.1f} | ${s.total_cost_usd:.4f} |"
        )

    if report.judges and any(s.pricing_source != "mock_zero" for s in report.judges):
        sources = sorted({s.pricing_source for s in report.judges})
        lines.append(
            f"\n*Cost note: Estimated reference costs using `{', '.join(sources)}` per-1M token rates "
            "(override via `TRACEJUDGE_INPUT_COST_PER_1M` / `TRACEJUDGE_OUTPUT_COST_PER_1M`).*"
        )

    pairs_to_show = report.pairwise_comparisons or (
        [report.pairwise_requirement_metrics] if report.pairwise_requirement_metrics else []
    )
    if pairs_to_show:
        lines.extend(
            [
                "",
                "## Pairwise Requirement-Level Agreement",
                "",
                "| Pair | Shared Instances | Shared Leaves | Leaf Status Agreement | Leaf Score MAE | Overall Score MAE | Failure-Mode Agreement |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for pw in pairs_to_show:
            lines.append(
                f"| `{pw.judge_a}` vs `{pw.judge_b}` | {pw.shared_instances} | "
                f"{pw.shared_leaf_requirements} | {_fmt_pct(pw.leaf_status_agreement)} | "
                f"{_fmt_float(pw.leaf_score_mae)} | {_fmt_float(pw.overall_score_mae)} | "
                f"{_fmt_pct(pw.failure_mode_agreement)} |"
            )

    if report.per_instance_disagreements:
        lines.extend(["", "## Instance-Level Verdict / Score Divergences", ""])
        for item in report.per_instance_disagreements:
            lines.append(
                f"- **{item['instance_id']}** (ground_truth=`{item['ground_truth_resolved']}`): "
                f"verdicts={item['verdicts']}, scores={item['scores']}"
            )

    if report.per_requirement_disagreements:
        lines.extend(["", "## Leaf Requirement Disagreements", ""])
        lines.append("| Instance | Req ID | GT | Statuses | Scores | Failure Modes |")
        lines.append("|---|---|---|---|---|---|")
        for rd in report.per_requirement_disagreements[:25]:
            lines.append(
                f"| `{rd.instance_id}` | `{rd.requirement_id}` | `{rd.ground_truth_resolved}` | "
                f"`{rd.statuses}` | `{rd.scores}` | `{rd.failure_modes}` |"
            )

    return "\n".join(lines) + "\n"


def _cohens_kappa(tp: int, fp: int, tn: int, fn: int) -> float | None:
    total = tp + fp + tn + fn
    if total == 0:
        return None
    po = (tp + tn) / total
    p_yes = ((tp + fp) / total) * ((tp + fn) / total)
    p_no = ((tn + fn) / total) * ((tn + fp) / total)
    pe = p_yes + p_no
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "n/a"


def _fmt_float(val: float | None) -> str:
    return f"{val:.3f}" if val is not None else "n/a"
