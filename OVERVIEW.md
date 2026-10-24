# High-Level Overview: Regularized Recursive Self-Improvement (`rrsi_exp` v0.4.0)

This repository implements **Regularized Recursive Self-Improvement (RRSI)** ([arXiv:2609.24972](https://arxiv.org/abs/2609.24972)) combined with **AIDE²** ([arXiv:2609.26457](https://arxiv.org/abs/2609.26457)) to evolve an API-only **Terminus-2** CLI coding agent harness around frozen Gemini models.

---

## 1. Core Idea in 60 Seconds

When using a frozen LLM behind an API (`gemini-3.8-flash`), you cannot modify model weights. However, a large share of an agent's realized capability on terminal coding benchmarks (Terminal-Bench 2 / Harbor, SWE-bench Verified) is determined by its **Agent Harness ($H_t$)**—its system prompt, completion verification gate, context summarization prompt, terminal output interceptor, and reusable workspace skills (`SKILL.md`).

Instead of manually tuning prompts, RRSI runs an **outer evolutionary loop** (`RRSIHarnessOptimizer`) where a stronger Meta-Architect model (`gemini-4-argon`) inspects failed execution trajectories from the current champion harness ($H_{\text{inc}}$), consults the full historical ledger of accepted and rejected edits ($\mathcal{L}_t$), and proposes atomic mutations ($H'$).

---

## 2. How RRSI Prevents Overfitting (Algorithms 1 & 2)

```
┌────────────────────────────────────────────────────────────────────────────┐
│                        RRSI EVOLUTIONARY ROUND t                           │
├────────────────────────────────────────────────────────────────────────────┤
│ 1. Cosine Atomic Edit Budget (Eq. 4 & 9, Table 5):                         │
│    b_t = floor(1 + 3 * 0.5 * (1 + cos(pi * t / (T - 1))))  (4 -> 1)        │
│    Proposer views ALL 5 parent loci, declares at most b_t loci in          │
│    `edited_loci`, and ONLY `edited_loci[:b_t]` are applied.                │
│                                                                            │
│ 2. Stall Detection & Structured Exploration (Eq. 13 & 14):                 │
│    - Stall indicator sigma_t = I[S_hat_t - S_hat_{t-3} <= delta]           │
│    - Generates m=2 candidates; reserves m_draft=1 slot for untried         │
│      components U_t = K \ T_t when stalled                                 │
│    - Identifies unproductive components B_t over window n_prune=4          │
│                                                                            │
│ 3. Pre-Rollout Guards (0 Container Rollouts Wasted on Invalid Edits):      │
│    - Placeholder & AST Validator: checks `{instruction}`,                  │
│      `{terminal_state}`, `{skills_section}` in `system_prompt_template`,   │
│      `{terminal_output}` in `completion_gate_prompt`, `{history}` in       │
│      `summarization_prompt`, and AST safety of interceptor code            │
│    - 5-Locus Leakage Critic (`gemini-3.1-pro` + exact token scanner)       │
│    - Pre-Rollout Simplicity & B_t Pruner (`gemini-3.1-pro`)                │
│                                                                            │
│ 4. Isolated Docker Rollouts & Hardened In-Container Verifier:              │
│    - Runs inside task's `workdir` (`/app`, `/custom-workdir`, `/workspace`)│
│    - No `-v` host bind mounts (`docker cp` only -> zero root-owned files)  │
│    - Supports special tmux keys (`C-c`, `C-d`, `Enter`) without `-l`       │
│    - Kills `tmux` and all non-PID-1 processes (`/proc/[0-9]*`) & wipes     │
│      `/logs/verifier` BEFORE copying `/tests/test.sh` into container       │
│                                                                            │
│ 5. RRSI Noise-Band Acceptance Gate (Algorithm 2, Eq. 5, 7, 15-17):         │
│    - Excludes external API/network `infra_error` pairs from both arms;     │
│      scores harness/model validation failures (`MAX_TOKENS`) as `0.0`      │
│    - Stability Floor: S_hat(H') >= S* - delta  (delta = 0.017)             │
│    - Above Noise Band (delta_S > delta): delta_C <= 0.10 + 44.5 * delta_S  │
│    - Within Noise Band (delta_S <= delta): -w_c*delta_C + w_n*nu_t(H') > 0 │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Repository Layout

```text
rrsi_exp/
├── OVERVIEW.md                        # High-level conceptual overview (this file)
├── EXPLANATION.md                     # Deep-dive mathematical & architectural guide
├── README.md                          # CLI quickstart & usage commands
├── pyproject.toml                     # Package config (`rrsi-run` CLI entrypoint)
├── uv.lock                            # Locked reproducible dependency graph
├── docs/
│   └── OPUS_REVIEW_REMEDIATION.md     # Complete audit trail of Opus 5.5 reviews 1, 2 & 3
├── papers/
│   ├── rrsi.pdf                       # RRSI paper (arXiv:2609.24972)
│   └── aide2.pdf                      # AIDE^2 paper (arXiv:2609.26457)
├── tasks/
│   ├── harbor_real/                   # 3 real Harbor tasks (`hello-world`, `hello-workdir`, `hello-skills`)
│   └── tb2/                           # 5 synthetic TB2-formatted tasks for fast offline smoke tests
├── src/rrsi_exp/
│   ├── cli.py                         # CLI (`--mode single|pilot|demo|evolve`, `--resume`)
│   ├── gemini_tiered_client.py        # Tiered REST client (fail-fast 4xx, retry 429/5xx)
│   ├── terminus2_local_harness.py     # Docker & tmux runner, AST/process sandbox, verifier
│   ├── rrsi_optimizer.py              # RRSI Algorithms 1 & 2, gate, checkpoints
│   ├── benchmark_tasks.py             # 5-task synthetic cohort definitions
│   ├── denigma_zip_exporter.py        # Clean Harbor/Denigma `.zip` task bundler
│   ├── tasks/
│   │   └── tb2_loader.py              # Harbor / Terminal-Bench 2 directory loader
│   └── testing/
│       └── simulator.py               # Offline scripted fixture (used ONLY with `--simulate`)
├── tests/
│   ├── test_client.py                 # Client auth, usageMetadata, 4xx fail-fast tests
│   ├── test_gate.py                   # RRSI gate, anti-gaming novelty, edited_loci, power tests
│   └── test_harness.py                # Placeholders, C-c SIGINT, Harbor workdir/skills tests
└── experiments/
    └── demo_simulated/                # Offline scripted smoke-test fixture output (`--simulate`)
```

---

## 4. Quick Commands (Using `.venv`)

```bash
cd /usr/local/google/home/soumitran/Documents/rrsi_exp

# 1. Run the 22 unit & statistical power tests
./.venv/bin/python -m unittest discover -s tests -v

# 2. Run the 3 real Harbor tasks (`WORKDIR /app` and `/custom-workdir`) in Docker
./.venv/bin/rrsi-run --mode single --simulate --tb2-dir tasks/harbor_real

# 3. Run the 2-round offline scripted smoke-test workflow (`--simulate`)
./.venv/bin/rrsi-run --mode demo --simulate --output-dir experiments/demo_simulated --fresh

# 4. Run a live Gemini API pilot calibration on H0 (requires GEMINI_API_KEY)
export GEMINI_API_KEY="your-api-key"
./.venv/bin/rrsi-run --mode pilot --tb2-dir tasks/harbor_real --seeds 4

# 5. Run live multi-round RRSI evolution and resume from a checkpoint if interrupted
./.venv/bin/rrsi-run --mode evolve --tb2-dir /path/to/terminal-bench-2 --iterations 20 --seeds 2
./.venv/bin/rrsi-run --mode evolve --resume experiments/<run_dir>/checkpoints/latest.json
```
