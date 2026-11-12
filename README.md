# `rrsi_exp`: Contract-Based RRSI Evolution Engine & Modular `Terminus-2` Harness

Clean, decoupled implementation of **Regularized Recursive Self-Improvement (RRSI, `arXiv:2609.24972`)** separated strictly into:
1. **`harnesses/terminus2_base/`** — Self-contained open-source **`Terminus-2`** agent harness (`agent_loop.py`, `tmux_session.py`, `json_parser.py`, `interceptor_sandbox.py`, and its 5 editable components in `editable/`), implementing the agreed `AgentHarness` contract.
2. **`src/rrsi_exp/`** — Pure, harness-agnostic **RRSI Engine** (`contracts.py`, `llm_client.py`, `sandbox.py`, `task_loader.py`, `rrsi_optimizer.py`, `telemetry_ui.py`, `cli.py`) that hands tasks, isolated Docker sandboxes, and a stateless LLM provider to *any* compliant harness, runs post-rollout `verify.sh` tests, synthesizes failure root causes via a cached `pro`-tier **Trajectory Analyst (`F_t`)**, calls the Proposer (`argon`), Evolve-Only Leakage Critic (`pro`), and optional Simplicity Pruner (`pro`, off by default), and maintains calibrated per-round `editable/` state snapshots.

---

## Repository Structure

```text
rrsi_exp/
├── README.md
├── pyproject.toml
├── config/
│   ├── api_keys.example.txt          # Copy to `config/api_keys.txt` (gitignored) with your 1..7+ Gemini keys
│   └── api_keys.txt                  # Auto-detected standby reserve key pool (gitignored)
├── harnesses/
│   └── terminus2_base/               # COMPLETE SELF-CONTAINED TERMINUS-2 HARNESS PACKAGE
│       ├── README.md
│       ├── harness.py                # Implements `AgentHarness` contract (`create_harness`)
│       ├── agent_loop.py             # Multi-turn loop, parse recovery, 2-step gate, 3-step QA summarization
│       ├── json_parser.py            # Upstream `TerminusJSONPlainParser` (brace extractor + auto-fixes)
│       ├── tmux_session.py           # Upstream `TmuxSession` (`bash --login`, 160x40, incremental diff, >16KB paste)
│       ├── interceptor_sandbox.py    # Subprocess-isolated `python3 -I` observation filter + 10KB byte limiter
│       └── editable/                 # Baseline H0 state of the 5 editable components:
│           ├── 1_prompt/system_prompt.txt
│           ├── 2_control_flow/completion_gate.txt
│           ├── 3_output_plumbing/interceptor.py
│           ├── 4_context_mgmt/summarizer_prompts.json
│           └── 5_skills/<skill_name>/SKILL.md
├── local_bench_rsi/                  # YOUR BENCHMARK TASKS GO HERE
│   ├── README.md                     # Step-by-step guide to the single canonical RRSI task format
│   ├── template_task/                # Ready-to-copy canonical task blueprint (`task.json`, `instruction.md`, `workspace/`, `tests/verify.sh`)
│   ├── train/                        # Put training tasks here (`--mode pilot` & `--mode train`)
│   └── test/                         # Put held-out test tasks here (`--mode test`)
├── src/rrsi_exp/                     # PURE HARNESS-AGNOSTIC RRSI ENGINE
│   ├── contracts.py                  # Agreed `AgentHarness`, `SandboxEnvironment`, & `LLMProvider` contract
│   ├── llm_client.py                 # Stateless Gemini REST client, sticky key pool, & backoff tracker
│   ├── sandbox.py                    # Isolated Docker sandbox, backoff-aware watchdog, & `verify.sh` runner
│   ├── task_loader.py                # Single canonical RRSI task loader (`TaskSpec`)
│   ├── rrsi_optimizer.py             # Pilot `delta` calibration, Analyst `F_t`, RRSI Alg. 1 & 2, & state archiving
│   ├── telemetry_ui.py               # Live Trajectory & Telemetry Inspector web server (`rrsi-ui`)
│   ├── cli.py                        # `rrsi-run` CLI entrypoint
│   └── testing/simulator.py          # Offline `--simulate` test fixture
├── tasks/sample_suite/{train,test}/  # 5 small canonical tasks for unit tests & `--simulate` smoke checks
├── experiments/                      # Per-run round reports, editable state snapshots, diffs, & checkpoints
├── docs/                             # Detailed conceptual, architectural, & review documentation
│   ├── TERMINUS2_ORIGINAL_HARNESS_EXPLAINED.md  # Deep dive into original open-source Terminus-2
│   ├── ARCHITECTURE_AND_5_VS_9_LOCI.md          # Contract architecture, 5 vs 9 loci, & full execution pipeline
│   ├── rrsi-explanation.md                      # Mathematical & conceptual tutorial on RRSI
│   ├── paper-explanation-overview.md            # 15-point team presentation guide
│   └── claude-review.md                         # Pre-run Claude Opus 5.5 review & 4-round resolution log
└── tests/                            # Automated unit, contract, failover, & watchdog test suite (25 tests)
```

---

## Key Operational Guarantees

1. **Agreed `AgentHarness` Contract (`src/rrsi_exp/contracts.py`):**
   `src/rrsi_exp/` never imports `terminus2_base` directly. Any future harness folder with `harness.py` (`create_harness() -> AgentHarness`) and an `editable/` subfolder works out of the box via `--harness-dir path/to/new_harness`.
2. **Task-Sticky Load Balancing + Mid-Task Failover (`SequentialReserveKeyPool`):**
   - Tasks execute **one by one sequentially** by default (`--parallel-trials 1`).
   - Task 1 starts on `key#1` and stays sticky on `key#1` for all turns of Task 1. When Task 1 finishes cleanly, Task 2 rotates to `key#2` (`key#1 -> key#2 -> ... -> key#7 -> key#1`), load-balancing RPM/RPD quota smoothly across your API keys.
   - Because `LLMProvider.chat(messages, ...)` is **stateless** over HTTP, if the active key hits a `429` quota/rate limit (or `5xx` / `401` / `403`) midway through Turn `k` of a task, `SequentialReserveKeyPool` immediately switches to the next healthy key (`key#(k+1)`) and retries Turn `k` without restarting; cross-thread backoff tracking (`TrialBackoffTracker`) excludes API rate-limit sleeps from task deadlines.
3. **Cohort-Calibrated Statistical Gate (`--mode pilot` $\rightarrow$ `--mode train`):**
   - `--mode pilot --seeds k` runs `2k` (`>= 4`) baseline `H0` seeds on `train/` to calibrate the 90th-percentile null noise band $\delta \ge 2 / N_{\text{trials}}$ and verify baseline difficulty (`20–60%` pass rate + `>= 3` mixed-variance tasks).
   - `--mode train` auto-scales Ridge cost slope $\beta_1 = 0.25 \times N_{\text{trials}}$ over `total_tokens`, enforces $\Delta S \ge 0$ inside the noise band, verifies `pilot.eval_seeds_k == len(selection_seeds)`, and persists $(\delta, \beta_0, \beta_1)$ across checkpoint resumes.
4. **Single Canonical Task Format & Content-Hashed Trial Cache:**
   - Every task uses `task.json` + `instruction.md` + optional `workspace/` + optional `Dockerfile` + `tests/verify.sh` (copied into the container *only after* `harness.solve()` finishes).
   - Trial caches embed a SHA-256 `cache_fingerprint` over `editable/` contents + runner code so mutated states never collide with stale results, while `harnesses/terminus2_base/editable/` stays untouched as `H0`.

---

## Quickstart Commands

### 1. Configure Standby Gemini API Keys
```bash
cp config/api_keys.example.txt config/api_keys.txt
# Paste your 1..7+ Gemini API keys (one per line; key#1 = primary, key#2..#7 = standby reserve)
```

### 2. Inspect Harness Contract, Standby Keys & Tasks
```bash
./.venv/bin/rrsi-run --mode inspect
```

### 3. Offline End-to-End Smoke Test (`--simulate` in Docker)
```bash
./.venv/bin/rrsi-run --mode demo --simulate --seeds 1 --output-dir experiments/smoke_demo --fresh
```

### 4. Ad-Hoc Task Experimentation (`--mode single`: Any Task, Any Harness State, Any Model)
Run individual task(s) with **Base `H0`**, **any logged intermediate round candidate**, or **`champion_editable/`**, and choose any rollout model via `--model` (alias for `--flash-model`):
```bash
# A) Run specific task(s) on Base H0 with a chosen model (defaults to 1 seed in `--mode single`)
./.venv/bin/rrsi-run --mode single --task-ids regex-log cobol-modernization \
  --model gemini-3.1-flash-lite --output-dir experiments/adhoc_base_flash

# B) Run on ANY logged intermediate candidate harness from a previous round!
./.venv/bin/rrsi-run --mode single --task-ids cobol-modernization \
  --editable-dir experiments/my_rrsi_run/rounds/round_02/slot_1_H3/editable \
  --model gemini-3.1-flash-lite --output-dir experiments/adhoc_round2_cand1

# C) Run on the evolved Champion harness with a stronger model (or multiple seeds)
./.venv/bin/rrsi-run --mode single --task-ids cobol-modernization \
  --editable-dir experiments/my_rrsi_run/champion_editable \
  --model gemini-3.5-flash --seeds 2 --output-dir experiments/adhoc_champ_flash

# D) Run a custom standalone task folder outside `local_bench_rsi/`
./.venv/bin/rrsi-run --mode single --task-dir path/to/my_custom_task \
  --model gemini-3.1-flash-lite --output-dir experiments/adhoc_custom
```

### 5. Pilot Calibration + Step-by-Step RRSI Training (`local_bench_rsi/train`)
```bash
# Step 5a: Run 2k-seed (=4 seeds) H0 pilot to calibrate noise band delta & check task readiness
./.venv/bin/rrsi-run --mode pilot --seeds 2 --output-dir experiments/my_rrsi_run

# Step 5b: Run Round 1 (evaluates H0 independently, runs cached Analyst + Argon Proposer + Gate, saves checkpoint)
./.venv/bin/rrsi-run --mode train --iterations 10 --rounds-to-run 1 --seeds 2 --output-dir experiments/my_rrsi_run

# Inspect Round 1 report, calibrated delta/beta1, patches, and evolved editable files:
cat experiments/my_rrsi_run/rounds/round_01/round_report.md
cat experiments/my_rrsi_run/rounds/round_01/slot_1_H1/diff_vs_parent.patch

# Re-run the exact same command to advance to Round 2 automatically!
./.venv/bin/rrsi-run --mode train --iterations 10 --rounds-to-run 1 --seeds 2 --output-dir experiments/my_rrsi_run
```

### 6. Blind Held-Out Test Evaluation (`local_bench_rsi/test`)
```bash
# Evaluates archived H0 vs Champion H* on unseen test tasks (--seeds 4 recommended for tighter CIs)
./.venv/bin/rrsi-run --mode test --seeds 4 --output-dir experiments/my_rrsi_run
```

### 7. Launch Trajectory & Telemetry Inspector Web UI
```bash
./.venv/bin/rrsi-ui --port 8765
# Open http://soumitran2.c.googlers.com:8765 (or http://localhost:8765)
```

### 8. Run Full Automated Test Suite
```bash
./.venv/bin/python -m unittest discover -s tests -v
```
