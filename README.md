# TraceJudge — Trajectory-Level Agent Evaluation Harness

**TraceJudge** is a production-oriented, trajectory-level evaluation harness for coding agents, adapted from *"Agent-as-a-Judge: Evaluate Agents with Agents"* (Zhuge et al., ICML 2025, [arXiv:2410.10934](https://arxiv.org/abs/2410.10934)).

It pairs an active, stateful **LangGraph `AgentJudge`** (workspace/AST code inspection, OpenTelemetry trajectory span querying, network-isolated `linux/arm64` Docker sandbox execution, and hierarchical requirement grading) against two apples-to-apples baselines — an execution-augmented **`SinglePassExecJudge`** and a static **`SinglePassJudge`** — all sharing the exact same model, rubric, prioritized diff, trajectory summary, and verdict rollup aggregator.

---

## Architecture Overview

```text
EvaluationInstance (problem + unified diff + OTel TrajectoryTrace + hierarchical Rubric + optional workspace)
   │
   ├──► AgentJudge (LangGraph StateGraph)
   │      1. ingest_and_index        ─► topological sort of requirement DAG
   │      2. select_next_requirement ─► fresh, isolated evidence context (no cross-req memory contamination)
   │      3. route_verification      ─► decoupled VerificationRouter (dependency gating + check/sandbox plan)
   │      4. run_deterministic_checks─► pluggable DeterministicCheckRegistry + scheduled sandbox tests
   │      5. investigate_step ◄──► execute_tool (bounded steps)
   │           • Workspace Map (AST), File Slice, Code Search, Diff Inspection
   │           • OTel Trajectory Span Query & Detail
   │           • Network-Isolated Docker Sandbox (`run_in_sandbox`)
   │      6. grade_requirement       ─► structured Pydantic RequirementVerdict + decoupled EvidencePolicy
   │      7. aggregate_verdict       ─► shared VerdictAggregator hierarchical rollup
   │
   ├──► SinglePassExecJudge (Execution-Augmented Single-Pass Baseline)
   │      • Runs the same upfront deterministic checks + Docker sandbox commands as AgentJudge
   │      • Injects that grounded evidence into ONE LLM call, applies deterministic/sandbox EvidencePolicy,
   │        and rolls up via the shared VerdictAggregator
   │      • Isolates the value of the multi-step agent loop from sandbox execution
   │
   └──► SinglePassJudge (Static Single-Pass Baseline)
          • Same NIM model, rubric, diff, head+test+tail trajectory summary, and VerdictAggregator
          • Reports alignment, FPR, F1, Cohen's κ, GT leaf accuracy/FPR, latency, tokens, and estimated reference cost
```

### Key Design Choices
- **Paper-grounded ablation:** Retains the highest-value modules (`Graph`, `Locate`/`Read`, `Retrieve`, `Ask`) while deliberately omitting mutable cross-requirement `Memory` and free-form `Planning` in favor of a deterministic topological DAG runner with isolated per-requirement evidence contexts.
- **Decoupled verification & verdict layers:**
  - `src/tracejudge/verifiers/checks.py` — `DeterministicCheckRegistry` (register extra checks without editing the judge).
  - `src/tracejudge/verifiers/router.py` — `VerificationRouter` (add custom routing rules via `router.add_rule(...)`).
  - `src/tracejudge/verifiers/policy.py` — `EvidencePolicy` (enforce citation validity, deterministic check gating, mandatory sandbox evidence, and custom `policy.add_hook(...)` gates).
  - `src/tracejudge/verifiers/aggregator.py` — `VerdictAggregator` shared identically by all three judges (`AgentJudge`, `SinglePassExecJudge`, and `SinglePassJudge`).
- **OpenTelemetry-compatible telemetry:** Both agent trajectories and judge execution steps use `TraceSpan` / `TrajectoryTrace` with direct OTLP/JSON export (`--otlp-out`).
- **NVIDIA NIM + Zero-Cost Mock:** Dynamically discovers and validates active NIM model slugs via `GET /v1/models`, streams completions with `reasoning_content` and `<think>...</think>` extraction, auto-expands `max_tokens` if reasoning truncates output, enforces a sliding-window RPM rate limiter (default 38 RPM) with `Retry-After`-aware backoff, and supports zero-cost deterministic `--mock` mode.

---

## Experimental Results & Honest Findings

Live evaluations below were run on the final codebase with `nvidia/nemotron-3.5-lightning-30b-a3b` (`--no-thinking`) and native `linux/arm64` Docker containers (`--network=none`, `--read-only`). Costs are reference estimates based on published per-1M token rates (`src/tracejudge/llm/pricing.py`).

### Track B — Executable Python Mini-Repos (`N = 10`, 40 labeled leaves, 2 repeated live Docker runs)

| Judge | Task Align (Run 1 / Run 2) | Task FPR | GT Leaf Acc (Run 1 / Run 2) | GT Leaf FPR | 2-Run Task / Leaf Flips | Mean Latency | Mean Tokens | Est. Ref. Cost / 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `agent_judge` | **100.0% / 100.0%** | **0.0%** | **97.5% / 97.5%** | **0.0%** | **0/10 / 0/40 (0.0%)** | 24.1–30.6s | 9.5k–9.8k | $0.0172–$0.0177 |
| `single_pass_exec_judge` | **100.0% / 100.0%** | **0.0%** | 87.5% / 87.5% | **0.0%** | 0/10 / 3/40 (7.5%) | 11.7–12.6s | 2.1k | $0.0046 |
| `single_pass_judge` (static) | 70.0% / 80.0% | 33.3–50.0% | 87.5% / 87.5% | 37.5–50.0% | 1/10 / 2/40 (5.0%) | 9.0–17.2s | 1.4k | $0.0034–$0.0035 |

- **Where isolated execution wins:** Static `single_pass_judge` suffers a **33.3%–50.0% False-Pass Rate** on plausible diffs hiding boundary bugs (`mini-02`), cross-module contract regressions (`mini-06`), and shared mutable state leaks (`mini-08`). Both execution-grounded judges achieve **100.0% task alignment** and **0.0% FPR** across both repeated runs.
- **Where multi-step isolation vs. single-pass execution wins:** For binary CI gating, `single_pass_exec_judge` matches `agent_judge`'s `100.0%` task alignment and `0/10` task flips at ~2.2× lower latency and ~3.8× lower cost. For fine-grained requirement diagnostics, `agent_judge`'s isolated per-leaf contexts beat `single_pass_exec_judge` on **GT Leaf Accuracy (97.5% vs. 87.5%)** and **leaf stability (0.0% vs. 7.5% leaf flips)** by preventing a failed test on `R1.2` from contaminating unrelated leaves.

### Track A — Real `SWE-rebench` Trajectories Without Executable Containers (Dev `N = 16` + Disjoint Held-Out `N = 16`)

| Judge | Dev Align / FPR / Recall | Held-Out Align / FPR / Recall | Pooled Align / FPR (`N = 32`) | Mean Tokens | Est. Ref. Cost / 16 |
|---|---:|---:|---:|---:|---:|
| `agent_judge` | 50.0% / 87.5% / 87.5% | **62.5% / 50.0%** / 75.0% | 56.2% / **68.8%** | 18.4k–18.5k | $0.0492–$0.0495 |
| `single_pass_exec_judge` *(det. checks only)* | 56.2% / 87.5% / 100.0% | 56.2% / 87.5% / 100.0% | 56.2% / 87.5% | 6.6k–6.8k | $0.0183–$0.0189 |
| `single_pass_judge` | 56.2% / 87.5% / 100.0% | 50.0% / 87.5% / 87.5% | 53.1% / 87.5% | 5.7k–5.9k | $0.0161–$0.0165 |

- **Honest limitation (static FPR floor):** Without executable repository containers, all three judges suffer a high **50.0%–87.5% FPR** (`75.0%–100.0%` on deceptive unresolved PRs where the evaluated agent's own generated tests passed) and low Cohen's κ (`0.000–0.250`). On the disjoint held-out split, `agent_judge` catches 4/8 unresolved PRs (`50.0%` FPR vs. `87.5%` for single-pass baselines) at the cost of 2 false negatives (`75.0%` recall) and ~3× higher token cost. Across both tracks, the core empirical finding is consistent: active sandbox execution—not static prompt/tool orchestration alone—is what eliminates false passes in coding-agent evaluation.

---

## Quickstart (Apple Silicon macOS / Python 3.13)

### 1. Install Dependencies
```bash
# Core + dev tools
uv sync --extra dev

# Optional: enable streaming fetch for Track A (nebius/SWE-rebench-openhands-trajectories)
uv sync --extra dev --extra benchmark
```

### 2. Configure `.env` (for live NVIDIA NIM runs)
```bash
cp .env.example .env
# Edit .env and set NVIDIA_API_KEY=nvapi-...
```

Verify active chat-capable NVIDIA NIM models dynamically:
```bash
uv run tracejudge models --chat-only
# Or zero-cost mock check:
uv run tracejudge models --mock --json
```

### 3. Run Track B Benchmark (Executable Python Mini-Repos + Live Docker Sandbox)
```bash
# Mock LLM + live network-isolated linux/arm64 Docker sandbox:
uv run tracejudge benchmark \
  --track mini-repos \
  --mock \
  --sandbox docker \
  --output results/mini_repos_docker.jsonl \
  --report-md results/mini_repos_docker.md

# Resume cleanly from JSONL checkpoint without re-running completed pairs:
uv run tracejudge benchmark \
  --track mini-repos \
  --mock \
  --sandbox docker \
  --output results/mini_repos_docker.jsonl \
  --resume

# Live NVIDIA NIM 3-way run (agent_judge vs single_pass_exec_judge vs single_pass_judge):
uv run tracejudge benchmark \
  --track mini-repos \
  --judge all \
  --model auto \
  --sandbox docker \
  --no-thinking \
  --output results/track_b_3way.jsonl \
  --report-md results/track_b_3way.md
```

### 4. Run Track A Benchmark (`nebius/SWE-rebench-openhands-trajectories`)
```bash
# Quick offline check using the bundled 4-trace fixture:
uv run tracejudge benchmark \
  --track swe-rebench \
  --data benchmarks/swe_rebench/sample_fixture.jsonl \
  --mock \
  --output results/swe_fixture.jsonl

# Stream a stratified real sample from Hugging Face (requires --extra benchmark):
uv run tracejudge fetch-swe-rebench \
  --count 20 \
  --output benchmarks/swe_rebench/cache/sample_20.jsonl

uv run tracejudge benchmark \
  --track swe-rebench \
  --data benchmarks/swe_rebench/cache/sample_20.jsonl \
  --model auto \
  --output results/swe_rebench_nim.jsonl \
  --report-md results/swe_rebench_nim.md
```

### 5. Single-Instance CI Gating, OTLP Export & Offline Report Comparison
```bash
uv run tracejudge evaluate benchmarks/mini_repos/01_invoice_clean_pass \
  --mock \
  --sandbox docker \
  --json-out results/eval.json \
  --otlp-out results/eval.otlp.json \
  --ci-gate

# Re-compute comparison metrics & Markdown tables from any saved JSONL checkpoint:
uv run tracejudge compare results/mini_repos_docker.jsonl --report-md results/summary.md
```
`--ci-gate` exits `0` on pass and `1` on failure.

---

## Testing & Linting
```bash
uv run ruff check src tests
uv run pytest -v                 # Runs unit tests + live Docker sandbox tests
uv run pytest -m "not docker"    # Runs purely mock/local tests (no Docker daemon needed)
```

---

## Project Layout
- `src/tracejudge/schemas/` — OTel-compatible spans, hierarchical `Rubric` DAG, `EvidenceItem`, `RequirementVerdict`, `EvaluationReport`, `EvaluationInstance`.
- `src/tracejudge/llm/` — NVIDIA NIM client (`/v1/models` verification, `reasoning_content`/`<think>` parsing, sliding-window rate limiter) and `MockLLMClient`.
- `src/tracejudge/sandbox/` — `DockerSandbox` (`--network=none`, `--read-only`, ephemeral patched workspace copy) and `LocalMockSandbox`.
- `src/tracejudge/tools/` — Workspace AST map, bounded file reader, diff reader, code search, OTel trajectory span query, and `JudgeToolkit`.
- `src/tracejudge/verifiers/` — Decoupled `DeterministicCheckRegistry`, `VerificationRouter`, `EvidencePolicy`, and `VerdictAggregator`.
- `src/tracejudge/judges/` — LangGraph `AgentJudge`, execution-augmented `SinglePassExecJudge`, and static `SinglePassJudge` baseline.
- `src/tracejudge/benchmarks/` — Track A (`SWE-rebench`) adapter/fetcher, Track B (`mini_repos`) loader, atomic JSONL checkpointing, metrics, and runner.
- `benchmarks/mini_repos/` — 10 executable Python mini-repos (4 PASS, 6 FAIL) covering clean single/multi-file fixes, boundary edge-case false pass, test gaming, hallucinated verification, partial hierarchical satisfaction, cross-module contract regression, and shared mutable state leaks.
- `docker/Dockerfile.sandbox` — Native `linux/arm64` Python 3.13 sandbox image.
