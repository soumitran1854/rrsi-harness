# High-Level Overview: RRSI + $\text{AIDE}^2$ for `Terminus-2`

This document gives you a **5-minute mental model** of what this repository does, the core concepts from the two research papers it implements, and how the files fit together.

> For the full mathematical equations, statistical proofs, and line-by-line code walkthrough, see [`EXPLANATION.md`](./EXPLANATION.md).

---

## 1. The Big Idea in One Paragraph

When you access a frontier LLM like Gemini (`gemini-3.8-flash`, `gemini-3.1-pro`, `gemini-4-argon`) through an **API**, the model weights $\theta$ are frozen—you cannot run gradient descent on them. However, an agent's real-world performance on coding and Linux terminal benchmarks depends just as heavily on its **Agent Harness ($H$)**—the scaffolding code that formats prompts, intercepts noisy terminal output, compresses long histories, provides reusable skills, and forces self-verification before completion. **Agent Harness Recursive Self-Improvement (RSI)** treats the harness $H$ as a mutable genome and uses stronger reasoning models to iteratively diagnose failures and evolve $H_0 \to H_1 \to \dots \to H^*$.

---

## 2. The Two Papers We Combine

| Paper | Core Problem Solved | What We Implement from It |
| :--- | :--- | :--- |
| **RRSI** (*Regularized Recursive Self-Improvement of Agent Harnesses*, [arXiv:2609.24972](https://arxiv.org/abs/2609.24972)) | Naive harness evolution quickly **overfits** to the training tasks (memorizing filenames, hardcoding answers, or bloating prompts). | **Proposal Regularization** (temporally annealed edit budget $k_t$ + UCB locus exploration) and **Selection Regularization** (pre-rollout Leakage Critic + Leave-One-Out Simplicity Pruner). |
| **$\text{AIDE}^2$** (*Recursive Self-Improvement of AI Research Agents*, [arXiv:2609.26457](https://arxiv.org/pdf/2609.26457)) | Evaluating candidates on the same tasks visible to the Proposer leaks validation signal and causes adaptive overfitting. | **Strict Three-Split Architecture** (`Train` / `Selection` / `Test`) + **Task-Clustered Paired Statistical Gate** across $S$ seeds + **Tiered Gemini Routing** (`flash` policy, `pro` critic, `argon` proposer). |

---

## 3. What Is Evolving? (The 5 Mutable Loci of `Terminus-2`)

Our target agent is **`Terminus-2`**, the standard JSON-over-`tmux` Linux CLI agent used in Harbor / Terminal-Bench 2.0. Every candidate harness $H_t$ has **5 mutable loci** (defined in [`Terminus2HarnessConfig`](./src/rrsi_exp/terminus2_local_harness.py)):

```mermaid
flowchart LR
    subgraph H["Terminus2HarnessConfig (H_t)"]
        L1["1. system_prompt_template\n(Planning & JSON rules)"]
        L2["2. completion_gate_prompt\n(2-step verification checklist)"]
        L3["3. summarization_prompt\n(Token-threshold context compaction)"]
        L4["4. observation_interceptor_code\n(Subprocess-sandboxed output hook)"]
        L5["5. skills\n(/workspace/.skills/<name>/SKILL.md)"]
    end
    H --> Docker["Isolated Docker Container\n(non-root UID, tmux, /tests/test.sh)"]
```

1. **`completion_gate_prompt`**: When `Terminus-2` first sets `"task_complete": true`, the harness intercepts it and injects this checklist. Stock `H0` only asks *"Are you sure?"*; evolved `H1` requires running a terminal self-test verifying file existence, JSON primitive types, and edge cases.
2. **`observation_interceptor_code`**: A pure Python function `intercept_observation(output, turn, history) -> str` (AST-validated and executed in a timeout-bounded child subprocess) that inspects raw `tmux` pane output and appends diagnostic hints when tracebacks or errors appear.
3. **`skills`**: Modular `<skill>/SKILL.md` guides materialized into `/workspace/.skills/` inside the container and indexed via `<available_skills>` XML.
4. **`system_prompt_template`**: The root prompt template containing `{instruction}` and `{terminal_state}`.
5. **`summarization_prompt`**: Instructions for the context-compression subagent when cumulative prompt tokens cross `summarization_token_threshold`.

---

## 4. How One Evolution Iteration Works

```mermaid
sequenceDiagram
    participant Train as Public Train Split (T_train)
    participant Argon as Proposer (gemini-4-argon)
    participant Critic as Pre-Rollout Critic & LOO Pruner (gemini-3.1-pro)
    participant Sel as Private Selection Split (T_sel x S seeds)
    participant Gate as Task-Clustered Statistical Gate

    Train->>Argon: Failed trajectories (commands + terminal output + verifier logs)
    Note over Argon: Blind to Selection scores!\nConstrained to k_t allowed loci
    Argon->>Critic: Candidate Harness H_cand
    Note over Critic: 1. Check placeholders & AST safety\n2. Deterministic + 5-locus LLM Leakage Critic\n(Rejects leaky candidates BEFORE any Docker runs!)
    Critic->>Train: Evaluate H_cand & run Leave-One-Out (LOO) Locus Ablation
    Critic->>Sel: Paired batch rollout of H_inc and H_cand inside Docker containers
    Sel->>Gate: Task-clustered diffs d_j = mean_s(g_cand(j,s) - g_inc(j,s))
    Gate-->>Argon: Coarse outcome only (accepted / rejected_leakage / rejected_gate)
```

1. **Public Train Diagnosis**: Only `T_train` failure trajectories are shown to the Proposer (`gemini-4-argon`).
2. **Pre-Rollout Integrity & Leakage Gate**: Before launching a single Docker container for the candidate, a deterministic string scanner + 5-locus LLM Critic (`gemini-3.1-pro`) checks for benchmark leakage or missing placeholders. Leaky candidates (like `H2`) are rejected immediately with **zero** rollouts spent.
3. **Leave-One-Out (LOO) Ablation Pruner**: If the Proposer edited multiple loci ($k_t \ge 2$), the Pruner reverts each modified locus one at a time on `T_train` and drops any edit that doesn't contribute to the score.
4. **Paired Private Selection Gate**: Both the incumbent $H_{\text{inc}}$ and candidate $H_{\text{cand}}$ are evaluated in the same batch across `T_sel` $\times$ $S$ seeds inside isolated Docker containers (with `/tests/test.sh` copied into the container *after* the agent finishes).
5. **Held-Out Test Check**: Once all $K$ iterations finish, the final champion $H^*$ is evaluated once on `T_test` to measure true Out-of-Distribution (OOD) gain.

---

## 5. Repository Structure at a Glance

```text
rrsi_exp/
├── .venv/                              # Dedicated uv virtual environment (Python 3.13)
├── pyproject.toml                      # Package config & `rrsi-run` CLI entrypoint
├── README.md                           # Quickstart & CLI reference
├── OVERVIEW.md                         # This high-level conceptual guide
├── EXPLANATION.md                      # Deep mathematical, statistical & code reference
├── docs/
│   ├── OPUS_REVIEW_REMEDIATION.md      # Item-by-item verification of all Opus 5.5 fixes
│   └── RSI_LITERATURE_AND_WORKFLOW.md  # Survey of RSI papers (2024–2026)
├── src/rrsi_exp/
│   ├── gemini_tiered_client.py         # Tiered Gemini router (x-goog-api-key header, usageMetadata, retries)
│   ├── terminus2_local_harness.py      # Docker container runner, subprocess interceptor, in-container verifier
│   ├── rrsi_optimizer.py               # RRSI + AIDE^2 optimizer, LOO pruner, task-clustered gate
│   ├── benchmark_tasks.py              # Binary {0, 1} tasks for Train, Selection, and Test splits
│   ├── denigma_zip_exporter.py         # Exports champion H* + task into Harbor/Denigma task.zip
│   └── cli.py                          # CLI supporting `--mode demo | pilot | evolve`
└── tests/
    └── test_rrsi_audit_fixes.py        # Automated unit & statistical test suite
```

---

## 6. Quick Commands (Using `uv`)

```bash
cd /usr/local/google/home/soumitran/Documents/rrsi_exp

# 1. Run the automated verification test suite (9 unit & statistical tests)
.venv/bin/python -m unittest discover -s tests -v

# 2. Run the 2-iteration Dockerized RRSI evolution workflow
.venv/bin/rrsi-run --mode demo

# 3. Run the H0 Calibration Pilot (measures task variance & sizes Selection split)
.venv/bin/rrsi-run --mode pilot --seeds 5

# 4. Run with your live Gemini API key
export GEMINI_API_KEY="your-api-key"
.venv/bin/rrsi-run --mode demo
```
