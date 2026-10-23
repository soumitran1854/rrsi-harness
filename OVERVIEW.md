# High-Level Overview: RRSI + $\text{AIDE}^2$ for `Terminus-2`

This document gives you a **5-minute mental model** of what this repository does, the core concepts from the two research papers in [`papers/`](./papers/), and how the codebase is organized.

> - For the full mathematical equations, algorithms, and code walkthrough, see [`EXPLANATION.md`](./EXPLANATION.md).
> - For the point-by-point verification matrix of the Claude Opus 5.5 code reviews, see [`docs/OPUS_REVIEW_REMEDIATION.md`](./docs/OPUS_REVIEW_REMEDIATION.md).

---

## 1. The Core Idea in One Paragraph

When you use a frontier LLM (`gemini-3.8-flash`, `gemini-3.1-pro`, `gemini-4-argon`) through an **API**, the model weights $\theta$ are frozen—you cannot run gradient descent on them. However, an agent's real-world success rate on coding and Linux terminal benchmarks depends heavily on its **Agent Harness ($H$)**—the scaffolding code that formats prompts, intercepts noisy terminal output, compresses long histories, provides reusable skills, and forces self-verification before completion. **Regularized Recursive Self-Improvement (RRSI)** treats the harness $H$ as a mutable software artifact and uses reasoning models to iteratively diagnose execution failures and evolve $H_0 \to H_1 \to \dots \to H^\star$ without overfitting to the benchmark tasks.

---

## 2. Reference Papers (`papers/`)

The original PDFs for both papers are stored in [`papers/rrsi.pdf`](./papers/rrsi.pdf) and [`papers/AIDE.pdf`](./papers/AIDE.pdf):

| Paper | Core Problem Solved | What We Implement from It |
| :--- | :--- | :--- |
| **RRSI** (*Regularized Recursive Self-Improvement of Agent Harnesses*, [arXiv:2609.24972](https://arxiv.org/abs/2609.24972), [`papers/rrsi.pdf`](./papers/rrsi.pdf)) | Unregularized harness evolution rapidly **overfits** to the evolve set (memorizing filenames, hardcoding outputs, or bloating token cost for tiny noisy gains). | **Algorithm 1 (Proposal Regularization)**: Cosine atomic edit budget $b_t$ ($4 \to 1$), full historical edit ledger $\mathcal{L}_t$ (Eq. 10), stall-triggered exploration ($\sigma_t$, $w=3$), and Lasso/$L_1$-style pruning targets ($\mathcal{B}_t$, $n_{\text{prune}}=4$).<br>**Algorithm 2 (Selection Regularization)**: Pre-rollout Leakage Critic + Noise-Band Acceptance Gate ($\delta = 0.017$, stability floor $\hat{S}(H') \ge S^\star - \delta$, gain-dependent cost rule $\Delta C \le \beta_0 + \beta_1 \Delta S$). |
| **$\text{AIDE}^2$** (*Recursive Self-Improvement of AI Research Agents*, [arXiv:2609.26457](https://arxiv.org/pdf/2609.26457), [`papers/AIDE.pdf`](./papers/AIDE.pdf)) | Outer-loop agent evolution needs strict separation between inner-loop task execution, per-trial token budgets, and held-out generalization grading. | Per-trial 64k policy-token cap, post-loop container verification, and held-out OOD benchmark evaluation ($\mathcal{D}_{\text{test}}$) plus optional `--eval-mode hybrid_three_split`. |

---

## 3. What Can Evolve in `Terminus-2`? (The 5 Loci & 9 RRSI Components)

In [`terminus2_local_harness.py`](./src/rrsi_exp/terminus2_local_harness.py), the mutable harness `Terminus2HarnessConfig` ($H_t$) exposes 5 concrete `Terminus-2` loci mapped onto RRSI's 9-component vocabulary $\mathcal{K}$ (`rrsi.pdf` Eq. 12):

```mermaid
flowchart LR
    subgraph H["Terminus2HarnessConfig (H_t)"]
        L1["1. system_prompt_template\n(RRSI: prompt)"]
        L2["2. completion_gate_prompt\n(RRSI: control_flow / config)"]
        L3["3. observation_interceptor_code\n(RRSI: output_plumbing / client_tool)"]
        L4["4. summarization_prompt\n(RRSI: context_mgmt / subagent)"]
        L5["5. skills (SKILL.md files)\n(RRSI: skill / memory)"]
    end
    H --> Runner["Docker Container Runner\n(Ubuntu 24.04 + tmux, root inside,\nno host bind-mount)"]
    Runner --> Verifier["Post-Loop In-Container Verifier\n(kills agent procs, copies /tests,\nwrites binary {0.0, 1.0} reward)"]
```

---

## 4. How One Evolutionary Round ($t$) Works

```mermaid
sequenceDiagram
    participant Inc as Incumbent H_t
    participant Prop as Proposer (gemini-4-argon)
    participant Crit as Pre-Rollout Critic & Pruner
    participant Evolve as Evolve Set D_evolve (k=2 seeds)
    participant Gate as RRSI Noise-Band Gate (Algorithm 2)

    Inc->>Evolve: 1. Run H_t across D_evolve (k=2 trials/task)
    Evolve->>Prop: 2. Pass failed trajectories + full edit ledger L_t (Eq. 10) + stall/prune state (sigma_t, B_t)
    Prop->>Crit: 3. Propose m=2 candidates under Cosine Edit Budget b_t (4 -> 1)
    Crit->>Crit: 4. Validate placeholders/AST, run 5-locus Leakage Critic & pre-rollout Pruner
    alt Leakage C_leak > 0.20 or invalid syntax
        Crit-->>Gate: REJECT PRE-ROLLOUT (0 container trials run!)
    else Passes Critic & Pruner
        Crit->>Evolve: 5. Evaluate pruned candidate H' on D_evolve (k=2 trials/task)
        Evolve->>Gate: 6. Exclude any infra_error pairs in both arms; compute delta_S, delta_C, nu_t
        Gate->>Gate: 7. Check floor S_hat(H') >= S* - delta and cost/within-band rule (Eq. 7 & 17)
    end
```

---

## 5. Repository Layout

```text
rrsi_exp/
├── pyproject.toml                      # PEP 621 / uv configuration (`rrsi-run` CLI)
├── uv.lock                             # Reproducible lockfile (`include-system-site-packages = false`)
├── README.md                           # Quickstart & CLI guide
├── OVERVIEW.md                         # This high-level conceptual guide
├── EXPLANATION.md                      # Detailed mathematical, statistical & code reference
├── papers/                             # Reference PDFs checked for paper fidelity
│   ├── rrsi.pdf                        # RRSI (arXiv:2609.24972)
│   └── AIDE.pdf                        # AIDE^2 (arXiv:2609.26457)
├── docs/
│   ├── OPUS_REVIEW_REMEDIATION.md      # Verification matrix for Opus 5.5 Reviews #1 and #2
│   └── RSI_LITERATURE_AND_WORKFLOW.md  # Background literature survey
├── tasks/
│   └── tb2/                            # Harbor / Terminal-Bench 2 task directories on disk
├── src/rrsi_exp/
│   ├── gemini_tiered_client.py         # Tiered Gemini client (header auth, fail-fast 4xx, RPM limiter)
│   ├── terminus2_local_harness.py      # Docker container runner & hardened post-loop verifier
│   ├── rrsi_optimizer.py               # RRSI Algorithms 1 & 2, noise-band calibration, checkpoints
│   ├── benchmark_tasks.py              # Task setup definitions (no simulator code)
│   ├── denigma_zip_exporter.py         # Harbor / Denigma `.zip` task bundle exporter
│   ├── cli.py                          # CLI entry point (`rrsi-run`)
│   ├── tasks/
│   │   └── tb2_loader.py               # Terminal-Bench 2 / Harbor task directory loader
│   └── testing/
│       └── simulator.py                # Offline deterministic test fixture (used only with --simulate)
└── tests/
    ├── test_gate.py                    # RRSI Algorithm 1 & 2, gate power simulation, infra exclusion
    ├── test_harness.py                 # Prompt/AST guards, >2s wait timing, workspace guard, TB2 loader
    └── test_client.py                  # Header auth, usageMetadata, fail-fast 4xx, seed perturbation
```
