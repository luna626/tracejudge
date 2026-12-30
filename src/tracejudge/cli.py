"""CI-friendly CLI for TraceJudge."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.table import Table

from tracejudge.benchmarks.checkpoint import CheckpointStore
from tracejudge.benchmarks.metrics import compute_comparison, render_markdown_comparison
from tracejudge.benchmarks.mini_repos import load_all_mini_repos, load_mini_repo_case
from tracejudge.benchmarks.runner import run_benchmark
from tracejudge.benchmarks.swe_rebench import fetch_swe_rebench_sample, load_swe_rebench_jsonl
from tracejudge.judges.agent_judge import AgentJudge, AgentJudgeConfig
from tracejudge.judges.single_pass_judge import SinglePassExecJudge, SinglePassJudge
from tracejudge.llm.base import LLMClient
from tracejudge.llm.mock_client import MockLLMClient
from tracejudge.llm.nim_client import NIMClient, NIMConfig, fetch_nim_models, is_chat_model_slug
from tracejudge.sandbox.base import SandboxBackend
from tracejudge.sandbox.docker_sandbox import DockerSandbox
from tracejudge.sandbox.mock_sandbox import LocalMockSandbox
from tracejudge.schemas.task import EvaluationInstance
from tracejudge.schemas.telemetry import TrajectoryTrace

app = typer.Typer(
    name="tracejudge",
    help="Trajectory-Level Agent Evaluation Harness (AgentJudge, SinglePassExecJudge, and SinglePassJudge).",
    no_args_is_help=True,
)
console = Console()


def _build_llm(
    *,
    mock: bool,
    model: str,
    rpm: int,
    max_tokens: int,
    no_thinking: bool = False,
) -> LLMClient:
    if mock:
        return MockLLMClient()
    return NIMClient(
        NIMConfig(
            model=model,
            rpm=rpm,
            max_tokens=max_tokens,
            enable_thinking=False if no_thinking else None,
        )
    )


def _build_sandbox(sandbox_mode: Literal["auto", "docker", "mock", "local"]) -> SandboxBackend:
    if sandbox_mode == "mock":
        return LocalMockSandbox(execute_pytest_locally=False)
    if sandbox_mode == "local":
        return LocalMockSandbox(execute_pytest_locally=True)
    docker = DockerSandbox()
    if sandbox_mode == "docker":
        if not docker.is_available():
            raise typer.BadParameter(
                "Docker daemon is not reachable. Start Docker Desktop or pass --sandbox mock."
            )
        return docker
    # auto: prefer Docker when available, else safe local pytest fallback
    return docker if docker.is_available() else LocalMockSandbox(execute_pytest_locally=True)


@app.command()
def models(
    mock: bool = typer.Option(False, "--mock", help="Return mock model slug without calling NIM."),
    filter_text: str = typer.Option("", "--filter", "-f", help="Substring filter on model slugs."),
    chat_only: bool = typer.Option(
        False,
        "--chat-only",
        help="Exclude embedding, translation, guardrail, and specialized non-chat models.",
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit raw JSON list for CI pipelines."),
) -> None:
    """List active NVIDIA NIM model slugs via GET /v1/models."""
    slugs = MockLLMClient().list_models() if mock else fetch_nim_models()
    if chat_only and not mock:
        slugs = [s for s in slugs if is_chat_model_slug(s)]
    if filter_text:
        needle = filter_text.lower()
        slugs = [s for s in slugs if needle in s.lower()]

    if json_out:
        typer.echo(json.dumps(slugs, indent=2))
        return

    console.print(f"[bold]Active models ({len(slugs)}):[/bold]")
    for slug in slugs:
        console.print(f"  - {slug}")


@app.command()
def evaluate(
    target: Path = typer.Argument(
        ...,
        exists=True,
        help="Path to a mini-repo case directory, case.json, or EvaluationInstance JSON file.",
    ),
    judge: Literal["agent", "single", "single_exec", "both", "all"] = typer.Option(
        "agent", "--judge", "-j"
    ),
    mock: bool = typer.Option(False, "--mock", help="Use deterministic zero-cost mock LLM."),
    model: str = typer.Option("auto", "--model", "-m", help="NVIDIA NIM model slug or 'auto'."),
    sandbox: Literal["auto", "docker", "mock", "local"] = typer.Option("auto", "--sandbox"),
    rpm: int = typer.Option(38, "--rpm", help="Max NIM requests per minute."),
    max_tokens: int = typer.Option(4096, "--max-tokens", help="Max tokens per LLM call."),
    max_steps: int = typer.Option(
        2, "--max-steps", help="Max investigation steps per requirement."
    ),
    no_thinking: bool = typer.Option(
        False,
        "--no-thinking",
        help="Disable reasoning traces via chat_template_kwargs for faster NIM runs.",
    ),
    json_out: Path | None = typer.Option(None, "--json-out", help="Write EvaluationReport JSON."),
    otlp_out: Path | None = typer.Option(
        None, "--otlp-out", help="Write judge spans as OTLP JSON."
    ),
    ci_gate: bool = typer.Option(
        False,
        "--ci-gate",
        help="Exit with code 1 if any evaluated judge marks the instance as failed.",
    ),
) -> None:
    """Evaluate a single agent trajectory / mini-repo instance."""
    if target.is_dir() or target.name == "case.json":
        instance = load_mini_repo_case(target)
    else:
        instance = EvaluationInstance.model_validate_json(target.read_text(encoding="utf-8"))

    llm = _build_llm(
        mock=mock, model=model, rpm=rpm, max_tokens=max_tokens, no_thinking=no_thinking
    )
    sbx = _build_sandbox(sandbox)

    reports = []
    if judge in ("agent", "both", "all"):
        ag = AgentJudge(
            llm,
            sandbox=sbx,
            config=AgentJudgeConfig(max_steps_per_requirement=max_steps, max_tokens=max_tokens),
        )
        reports.append(ag.evaluate(instance))
    if judge in ("single_exec", "all"):
        se = SinglePassExecJudge(llm, sandbox=sbx, max_tokens=max_tokens)
        reports.append(se.evaluate(instance))
    if judge in ("single", "both", "all"):
        sp = SinglePassJudge(llm, max_tokens=max_tokens)
        reports.append(sp.evaluate(instance))

    for rep in reports:
        table = Table(
            title=f"{rep.judge_type} — {rep.instance_id} ({rep.overall_status.value.upper()} {rep.overall_score:.2f})"
        )
        table.add_column("Req ID")
        table.add_column("Leaf")
        table.add_column("Status")
        table.add_column("Score", justify="right")
        table.add_column("Failure Mode")
        table.add_column("Rationale")
        for v in rep.requirement_verdicts:
            table.add_row(
                v.requirement_id,
                "yes" if v.is_leaf else "parent",
                v.status.value,
                f"{v.score:.2f}",
                v.failure_mode.value,
                v.rationale[:90],
            )
        console.print(table)
        console.print(
            f"  Model: {rep.model} | Latency: {rep.usage.latency_seconds:.2f}s | "
            f"Tokens: {rep.usage.total_tokens} | Tools: {rep.usage.tool_calls} "
            f"(sandbox={rep.usage.sandbox_calls}) | Passed: {rep.passed}"
        )

    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = [r.model_dump() for r in reports] if len(reports) > 1 else reports[0].model_dump()
        json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        console.print(f"Wrote JSON report -> {json_out}")

    if otlp_out and reports:
        otlp_out.parent.mkdir(parents=True, exist_ok=True)
        trace = TrajectoryTrace(
            trace_id=str(reports[0].metadata.get("trace_id", "0" * 32)),
            service_name=f"tracejudge-{reports[0].judge_type}",
            spans=reports[0].judge_spans,
        )
        otlp_out.write_text(json.dumps(trace.to_otlp_json(), indent=2), encoding="utf-8")
        console.print(f"Wrote OTLP judge spans -> {otlp_out}")

    if ci_gate and any(not r.passed for r in reports):
        raise typer.Exit(code=1)


@app.command()
def benchmark(
    track: Literal["mini-repos", "swe-rebench"] = typer.Option("mini-repos", "--track", "-t"),
    data: Path | None = typer.Option(
        None,
        "--data",
        help="Path to mini_repos directory (Track B) or SWE-rebench JSONL file (Track A).",
    ),
    judge: Literal["agent", "single", "single_exec", "both", "all"] = typer.Option(
        "both", "--judge", "-j"
    ),
    mock: bool = typer.Option(False, "--mock", help="Use deterministic zero-cost mock LLM."),
    model: str = typer.Option("auto", "--model", "-m", help="NVIDIA NIM model slug or 'auto'."),
    sandbox: Literal["auto", "docker", "mock", "local"] = typer.Option("auto", "--sandbox"),
    limit: int | None = typer.Option(None, "--limit", "-n", help="Max benchmark instances to run."),
    rpm: int = typer.Option(38, "--rpm", help="Max NIM requests per minute."),
    max_tokens: int = typer.Option(4096, "--max-tokens", help="Max tokens per LLM call."),
    max_steps: int = typer.Option(
        2, "--max-steps", help="Max investigation steps per requirement."
    ),
    no_thinking: bool = typer.Option(
        False,
        "--no-thinking",
        help="Disable reasoning traces via chat_template_kwargs for faster NIM runs.",
    ),
    output: Path = typer.Option(
        Path("results/benchmark.jsonl"), "--output", "-o", help="JSONL checkpoint output path."
    ),
    resume: bool = typer.Option(False, "--resume", help="Resume from existing JSONL checkpoint."),
    report_md: Path | None = typer.Option(
        None, "--report-md", help="Optional Markdown comparison report path."
    ),
) -> None:
    """Run Track A (SWE-rebench) or Track B (executable mini-repos) benchmark with checkpoint/resume."""
    if track == "mini-repos":
        instances = load_all_mini_repos(data)
    else:
        if data is None or not data.exists():
            raise typer.BadParameter(
                "For --track swe-rebench, pass --data <path-to-sample.jsonl>. "
                "Generate one first via `tracejudge fetch-swe-rebench`."
            )
        instances = load_swe_rebench_jsonl(data, limit=limit)

    if limit is not None:
        instances = instances[:limit]

    llm = _build_llm(
        mock=mock, model=model, rpm=rpm, max_tokens=max_tokens, no_thinking=no_thinking
    )
    sbx = _build_sandbox(sandbox) if track == "mini-repos" else None
    console.print(
        f"[bold]Model:[/bold] {llm.model} | [bold]Track:[/bold] {track} | "
        f"[bold]Instances:[/bold] {len(instances)} | "
        f"[bold]Sandbox:[/bold] {sbx.backend_name if sbx else 'none'}"
    )

    agent_j = AgentJudge(
        llm,
        sandbox=sbx,
        config=AgentJudgeConfig(max_steps_per_requirement=max_steps, max_tokens=max_tokens),
    )
    single_exec_j = SinglePassExecJudge(llm, sandbox=sbx, max_tokens=max_tokens)
    single_j = SinglePassJudge(llm, max_tokens=max_tokens)

    def _log_progress(rep, skipped: bool) -> None:
        tag = "[cyan]RESUME[/cyan]" if skipped else "[green]DONE[/green]"
        console.print(
            f"{tag} {rep.instance_id} | {rep.judge_type:22s} | "
            f"passed={str(rep.passed):5s} (gt={rep.ground_truth_resolved}) | "
            f"score={rep.overall_score:.2f} | {rep.usage.latency_seconds:.2f}s"
        )

    _reports, comparison = run_benchmark(
        instances,
        agent_judge=agent_j,
        single_exec_judge=single_exec_j,
        single_judge=single_j,
        mode=judge,
        checkpoint_path=output,
        resume=resume,
        on_result=_log_progress,
    )

    md = render_markdown_comparison(comparison)
    console.print("\n" + md)
    if report_md:
        report_md.parent.mkdir(parents=True, exist_ok=True)
        report_md.write_text(md, encoding="utf-8")
        console.print(f"Wrote Markdown report -> {report_md}")


@app.command("fetch-swe-rebench")
def fetch_swe_rebench_cmd(
    output: Path = typer.Option(
        Path("benchmarks/swe_rebench/cache/sample.jsonl"),
        "--output",
        "-o",
        help="Destination JSONL path for cached SWE-rebench traces.",
    ),
    count: int = typer.Option(20, "--count", "-n", help="Number of instances to fetch."),
    balanced: bool = typer.Option(
        True, "--balanced/--unbalanced", help="Balance resolved=1 and resolved=0."
    ),
    prefer_deceptive: bool = typer.Option(
        True,
        "--prefer-deceptive/--no-prefer-deceptive",
        help="Prioritize unresolved traces where the agent's own generated tests passed.",
    ),
    exclude_from: list[Path] | None = typer.Option(
        None,
        "--exclude-from",
        help="Optional JSONL file(s) whose instance_id values should be excluded for disjoint held-out splits.",
    ),
) -> None:
    """Fetch a curated Track A subset from nebius/SWE-rebench-openhands-trajectories."""
    exclude_ids: set[str] = set()
    for ex_path in exclude_from or []:
        if ex_path.exists():
            for line in ex_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    iid = json.loads(line).get("instance_id")
                    if iid:
                        exclude_ids.add(str(iid))
                except json.JSONDecodeError:
                    continue

    dest, stats = fetch_swe_rebench_sample(
        output,
        count=count,
        balanced=balanced,
        prefer_deceptive=prefer_deceptive,
        exclude_ids=exclude_ids or None,
    )
    console.print(f"[green]Saved {stats['total']} instances -> {dest}[/green]")
    console.print(
        f"  resolved={stats['resolved']} | unresolved={stats['unresolved']} "
        f"| deceptive_unresolved(pred_passes_gen_tests>0)={stats['deceptive_unresolved']}"
    )
    # PyArrow/datasets streaming over multi-GB remote Parquet files can leave non-daemon
    # I/O prefetch threads open after early break; flush output and exit cleanly for CLI runs.
    sys.stdout.flush()
    sys.stderr.flush()
    if not os.getenv("PYTEST_CURRENT_TEST"):
        os._exit(0)


@app.command()
def compare(
    results_jsonl: Path = typer.Argument(
        ..., exists=True, help="Path to benchmark checkpoint JSONL."
    ),
    json_out: bool = typer.Option(False, "--json", help="Output comparison report as JSON."),
    report_md: Path | None = typer.Option(
        None, "--report-md", help="Save Markdown report to path."
    ),
) -> None:
    """Compute apples-to-apples alignment, FPR, Cohen's kappa, latency, and cost from a JSONL run."""
    reports = CheckpointStore(results_jsonl).load_reports()
    comparison = compute_comparison(reports)
    if json_out:
        typer.echo(comparison.model_dump_json(indent=2))
        return
    md = render_markdown_comparison(comparison)
    console.print(md)
    if report_md:
        report_md.parent.mkdir(parents=True, exist_ok=True)
        report_md.write_text(md, encoding="utf-8")
        console.print(f"Wrote Markdown report -> {report_md}")


if __name__ == "__main__":
    app()
