# RRSI + $\text{AIDE}^2$ Terminus-2 Agent Harness Optimizer (`rrsi_exp`)

An audit-hardened Python package implementing **Regularized Recursive Self-Improvement (RRSI, [arXiv:2609.24972](https://arxiv.org/abs/2609.24972))** combined with **$\text{AIDE}^2$ ([arXiv:2609.26457](https://arxiv.org/pdf/2609.26457))** for the **`Terminus-2`** Linux CLI agent harness using tiered Gemini models (`gemini-3.8-flash`, `gemini-3.1-pro`, `gemini-4-argon`) and isolated Docker containers.

---

## Documentation Index

1. **[`OVERVIEW.md`](./OVERVIEW.md) — High-Level Understanding Guide (Start Here)**:
   - Quick 5-minute conceptual overview of API-only Agent Harness RSI, the 5 mutable loci of `Terminus-2`, the 3 task splits (`Train` / `Selection` / `Test`), and the architecture diagram.
2. **[`EXPLANATION.md`](./EXPLANATION.md) — Detailed Mathematical & Implementation Reference**:
   - Complete equations, statistical proofs (task-clustered paired $t$-test & exact sign-flip permutation test), leave-one-out locus ablation pruner, in-container verification security, and step-by-step walkthrough of `audit_log.jsonl`.
3. **[`docs/OPUS_REVIEW_REMEDIATION.md`](./docs/OPUS_REVIEW_REMEDIATION.md) — Opus 5.5 Audit Remediation Matrix**:
   - Item-by-item table mapping every P0, P1, and P2 finding from Claude Opus 5.5's code review to its exact code fix and unit test.
4. **[`docs/RSI_LITERATURE_AND_WORKFLOW.md`](./docs/RSI_LITERATURE_AND_WORKFLOW.md) — RSI Literature Survey (2024–2026)**:
   - Background survey comparing ADAS, Darwin Gödel Machine (DGM), AlphaEvolve, RRSI, and $\text{AIDE}^2$.

---

## Repository Structure

```text
/usr/local/google/home/soumitran/Documents/rrsi_exp/
├── .venv/                              # Dedicated uv virtual environment (Python 3.13)
├── pyproject.toml                      # PEP 621 / uv package config (`rrsi-run` CLI script)
├── README.md                           # Quickstart & repository map
├── OVERVIEW.md                         # High-level conceptual & architectural guide
├── EXPLANATION.md                      # Detailed mathematical, statistical & code reference
├── docs/
│   ├── OPUS_REVIEW_REMEDIATION.md      # Verification matrix for all Opus 5.5 P0/P1/P2 fixes
│   └── RSI_LITERATURE_AND_WORKFLOW.md  # Survey of RSI literature
├── src/rrsi_exp/
│   ├── __init__.py
│   ├── gemini_tiered_client.py         # Tiered Gemini Router (`x-goog-api-key` header, `usageMetadata`, backoff, schema)
│   ├── terminus2_local_harness.py      # Docker Container Runner (non-root UID, in-container `/tests/test.sh`, subprocess interceptor)
│   ├── rrsi_optimizer.py               # RRSI + AIDE^2 Optimizer (blind Selection history, LOO ablation pruner, task-clustered gate)
│   ├── benchmark_tasks.py              # Binary {0.0, 1.0} tasks for Train, Selection, and Held-Out Test splits
│   ├── denigma_zip_exporter.py         # Harbor / Denigma `task.zip` bundle exporter & validator
│   └── cli.py                          # Main CLI entrypoint (`--mode demo | pilot | evolve`)
├── tests/
│   └── test_rrsi_audit_fixes.py        # 9 automated unit & Monte Carlo statistical tests
├── run_rrsi_demo.py                    # Top-level runner script
├── audit_log.jsonl                     # Per-iteration JSONL audit log
├── rrsi_telemetry.json                 # Complete run telemetry & model tier token summary
├── checkpoints/                        # Resumable per-iteration optimizer state
├── diffs/                              # Post-prune unified `.patch` diffs (`H0_to_H1.patch`, `H1_to_H2.patch`)
├── exports/                            # Validated Harbor/Denigma `.zip` task bundles
└── runs/                               # Per-episode `trajectory.json` and container workspaces
```

---

## Quickstart with `uv` Virtual Environment

This project uses a dedicated **`uv`** virtual environment at `.venv/` (with `rrsi-exp` installed in editable mode):

```bash
cd /usr/local/google/home/soumitran/Documents/rrsi_exp

# Activate the uv virtual environment (or invoke `.venv/bin/rrsi-run` directly)
source .venv/bin/activate
```

*(If you ever want to recreate `.venv` from scratch)*:
```bash
uv venv .venv --python /usr/bin/python3 --system-site-packages
UV_LINK_MODE=copy uv pip install --python .venv/bin/python --no-build-isolation --no-deps -e .
```

### 1. Run the Automated Unit & Statistical Test Suite
```bash
.venv/bin/python -m unittest discover -s tests -v
```

### 2. Run the 2-Iteration Dockerized RRSI Workflow (`--mode demo`)
```bash
# Runs with live Gemini API if GEMINI_API_KEY is exported, or the deterministic
# offline smoke-test fixture if GEMINI_API_KEY is unset:
.venv/bin/rrsi-run --mode demo
```

### 3. Run the $H_0$ Calibration Pilot (`--mode pilot`)
Before launching a long live-API evolution run, measure $H_0$'s baseline pass rate, token distribution, and between-task variance across 5 seeds to size your Selection split:
```bash
export GEMINI_API_KEY="your-gemini-api-key"
.venv/bin/rrsi-run --mode pilot --seeds 5
```

### 4. Run Full Production Evolution (`--mode evolve`)
```bash
export GEMINI_API_KEY="your-gemini-api-key"
.venv/bin/rrsi-run --mode evolve --iterations 10 --seeds 3
```
