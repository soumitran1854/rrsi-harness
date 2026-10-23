# Detailed Technical & Mathematical Explanation: RRSI + $\text{AIDE}^2$ on `Terminus-2` (v0.3.0)

This document provides the complete mathematical formulation, paper-fidelity equations (`papers/rrsi.pdf` Algorithms 1 & 2, Table 5, and `papers/AIDE.pdf`), container security architecture, and module-by-module implementation reference for the `rrsi_exp` repository.

> - For a 5-minute mental model, start with [`OVERVIEW.md`](./OVERVIEW.md).
> - For the point-by-point verification matrix of the Claude Opus 5.5 reviews, see [`docs/OPUS_REVIEW_REMEDIATION.md`](./docs/OPUS_REVIEW_REMEDIATION.md).

---

## 1. Problem Formulation: API-Only Agent Harness RSI (`rrsi.pdf` Eq. 1–3)

Let $M_\theta$ be a frozen frontier LLM accessed strictly via an inference API (`gemini-3.8-flash`), where the model weights $\theta$ cannot be modified. An **Agent Harness** $H \in \mathcal{H}$ wraps $M_\theta$ to form a composite agent $A(H, M_\theta)$ interacting with a containerized Linux environment $\mathcal{E}$ (`tmux` inside Ubuntu 24.04 Docker containers) over a distribution of tasks $\mathcal{D}$.

In `Terminus-2` ([`terminus2_local_harness.py`](./src/rrsi_exp/terminus2_local_harness.py)), the harness $H_t$ is parameterized across 5 concrete `Terminus-2` loci mapped onto RRSI's 9-component vocabulary (`rrsi.pdf` Eq. 12, p. 21):

$$\mathcal{K} = \{\texttt{prompt}, \texttt{control\_flow}, \texttt{config}, \texttt{output\_plumbing}, \texttt{context\_mgmt}, \texttt{client\_tool}, \texttt{skill}, \texttt{memory}, \texttt{subagent}\}$$

with structural subset (`rrsi.pdf` Eq. 15, p. 22):

$$\mathcal{K}_{\text{str}} = \{\texttt{client\_tool}, \texttt{skill}, \texttt{memory}, \texttt{subagent}\}$$

| `Terminus-2` Locus | RRSI Component ($\ell \in \mathcal{K}$) | Role During Terminal Execution |
| :--- | :--- | :--- |
| `system_prompt_template` | `prompt` | Core system prompt formatting `{skills_section}`, `{instruction}`, and `{terminal_state}` (unescaped JSON schema). |
| `completion_gate_prompt` | `control_flow` / `config` | Verification checklist injected when the agent first proposes `"task_complete": true`. |
| `observation_interceptor_code` | `output_plumbing` / `client_tool` | Sandboxed Python hook `intercept_observation(terminal_output, turn_idx)` run in an isolated child process (`python3 -I`, `2.0s` timeout) before the model sees terminal output. |
| `summarization_prompt` | `context_mgmt` / `subagent` | Context-compression instruction triggered at `summarization_turn_threshold`. |
| `skills` (`list[SkillDocument]`) | `skill` / `memory` | Reusable `<skill>/SKILL.md` documents staged in `/workspace/.skills/<name>/SKILL.md`. |

---

## 2. Proposal Regularization (`rrsi.pdf` Algorithm 1, Eq. 4, 9–14)

### 2.1 Cosine-Annealed Atomic Edit Budget (`rrsi.pdf` Eq. 4 & 9, Table 5)

Unconstrained self-edit rounds allow the Proposer to bundle many loosely related edits at once, making credit assignment impossible. At round $t \in \{0, \dots, T-1\}$ of a $T$-round run (`compute_cosine_edit_budget()` in [`rrsi_optimizer.py`](./src/rrsi_exp/rrsi_optimizer.py)), the maximum number of atomic edits is annealed via a cosine schedule from $b_{\max} = 4$ down to $b_{\min} = 1$:

$$b_t = \left\lfloor b_{\min} + (b_{\max} - b_{\min}) \cdot \frac{1}{2}\bigl(1 + \cos(\pi t / T)\bigr) \right\rfloor, \qquad \|z_t\|_0 \le b_t$$

If a candidate modifies more than $b_t$ loci, excess edits beyond $b_t$ are automatically reverted back to the parent harness $H_t$ before evaluation.

### 2.2 Historical Edit Ledger & Evidence-Aware Credit Assignment (`rrsi.pdf` Eq. 10)

Following RRSI Eq. 10 (p. 21) and $\text{AIDE}^2$ Eq. 3, the Proposer receives the historical edit ledger:

$$\mathcal{L}_t = \bigl\{(t_i, \ell_i, h_i, d_i, \Delta S_i, \Delta C_i, a_i) : i \le n_t\bigr\}, \qquad a_i \in \{0, 1\}$$

where each record logs the round $t_i$, component tag $\ell_i \in \mathcal{K}$, falsifiable hypothesis $h_i$, diff summary $d_i$, measured score change $\Delta S_i$, relative policy-token cost change $\Delta C_i$, and acceptance indicator $a_i$.

### 2.3 Stall Detection & Structured Exploration (`rrsi.pdf` Eq. 13, Table 5)

Over a lookback window of $w = 3$ rounds, RRSI computes the binary stall indicator:

$$\sigma_t = \mathbb{I}\bigl[\hat{S}_t - \hat{S}_{\max(0, t-w)} \le \delta\bigr]$$

Let $\mathcal{T}_t = \{\ell_i : i \le n_t\}$ be the set of tried components and $\mathcal{U}_t = \mathcal{K} \setminus \mathcal{T}_t$ be the untried components. In each round, RRSI generates $m = 2$ candidate proposals ($H_t^{(1)}, H_t^{(2)}$); when $\sigma_t = 1$ and $\mathcal{U}_t \neq \emptyset$, $m_{\text{draft}} = 1$ candidate slot is explicitly reserved for exploring untried components in $\mathcal{U}_t$.

### 2.4 Lasso/$L_1$-Style Structural Pruning Window (`rrsi.pdf` Eq. 11 & 14, Table 5)

For each tried component $\ell \in \mathcal{T}_t$, RRSI tracks the best recent measured gain over a pruning window of $n_{\text{prune}} = 4$ rounds:

$$g_t(\ell) = \max\bigl\{\Delta S_i : \ell_i = \ell,\; t - t_i \le n_{\text{prune}}\bigr\}$$

Components with non-positive recent gain form the unproductive set:

$$\mathcal{B}_t = \bigl\{\ell \in \mathcal{T}_t : g_t(\ell) \le 0\bigr\}$$

which is passed to the Proposer as explicit deletion/simplification targets and pruned in `prune_candidate_pre_rollout()` **before** any trial rollouts occur (so the exact harness that is rolled out and scored is the harness that is kept and diffed).

---

## 3. Selection Regularization (`rrsi.pdf` Algorithm 2, Eq. 5–7, 15–17, Table 5)

### 3.1 Pre-Rollout Integrity & 5-Locus Anti-Leakage Critic

Before any Docker containers are launched for a candidate $H'$:
1. **Placeholder & AST Validation (`validate_integrity`)**: Rejects any candidate that drops `{instruction}`, `{terminal_state}`, or `{history}`, or violates the AST whitelist in `observation_interceptor_code`.
2. **Deterministic + LLM Leakage Critic (`run_pre_rollout_leakage_critic`)**: Scans all 5 loci against `task_id`s and `forbidden_leak_tokens` across all tasks, then audits all 5 loci with `gemini-4-argon` (failing closed with $C_{\text{leak}} = 1.0$ if the Critic errors). Any candidate with $C_{\text{leak}} > 0.20$ is rejected **pre-rollout** with `mean_policy_tokens = 0.0`.

### 3.2 Empirical Noise Band Calibration (`calibrate_noise_band_delta`)

Given repeated $H_0$ trials on $\mathcal{D}_{\text{evolve}}$ ($k \ge 2$ trials per task), `calibrate_noise_band_delta()` repeatedly splits each task's trials into two equal halves $A$ and $B$ and measures:

$$\hat{\delta} = \max\Bigl(0.017,\; \mathbb{E}\bigl[\bigl|\hat{S}_A(H_0) - \hat{S}_B(H_0)\bigr|\bigr]\Bigr)$$

matching RRSI Table 5's coding noise band $\delta = 0.017$.

### 3.3 RRSI Noise-Band Acceptance Rule (`compute_rrsi_acceptance_gate`)

For each candidate $H'$ evaluated on $\mathcal{D}_{\text{evolve}}$ ($k = 2$ trials per task):

1. **Infra-Error Pair Exclusion**: Incumbent and candidate trials are paired by `(task_id, seed)`. Any pair where **either** arm experienced `infra_error=True` is excluded from **both** arms so transient infrastructure errors are never scored as reward `0.0`. If $>20\%$ of pairs fail, the candidate is rejected with `rejected_infra_error`.
2. **Score, Cost, and Novelty**:
   $$\Delta S = \hat{S}(H') - \hat{S}(H_t), \qquad \Delta C = \frac{\hat{C}(H') - \hat{C}(H_t)}{\max(\hat{C}(H_t), 1)}, \qquad \nu_t(H') = \sum_{\ell \in \mathcal{K}_{\text{str}}} \mathbb{I}\bigl[\ell \in \text{comp}(H') \wedge N_t(\ell) = 0\bigr]$$
3. **Rule 1 — Noise-Adjusted Stability Floor (`rrsi.pdf` Eq. 5)**:
   $$\hat{S}(H') \ge S^\star - \delta, \qquad \text{where } S^\star = \max_{0 \le j \le t} \hat{S}(H_j)$$
4. **Rule 2 — Gain-Dependent Cost / Within-Band Admissibility (`rrsi.pdf` Algorithm 2, Eq. 7 & 17, Table 5)**:
   - **Above Noise Band ($\Delta S > \delta$)**: Admissible iff relative token cost growth satisfies:
     $$\Delta C \le \beta_0 + \beta_1 \Delta S \qquad (\beta_0 = 0.10,\; \beta_1 = 44.5)$$
   - **Within Noise Band ($\Delta S \le \delta$)**: Admissible iff:
     $$w_s \Delta S - w_c \Delta C + w_n \nu_t(H') > 0 \qquad (w_s = 0.0,\; w_c = 1.0,\; w_n = 0.10)$$
     Because $w_s = 0$ for coding (`rrsi.pdf` Table 5), a candidate whose score change is inside $[-\delta, \delta]$ is accepted **only** if it reduces token cost ($\Delta C < 0$) or introduces an unused structural component ($\nu_t(H') > 0$) without excessive cost growth.
5. **Non-Blocking Statistical Diagnostics (`rrsi.pdf` Appendix E.2)**:
   - Every candidate evaluation logs the **10,000-resample task-level paired bootstrap 95% confidence interval** (`bootstrap_ci_95`) and exact **sign-flip permutation $p$-value** (`p_value_perm`) in `audit_log.jsonl`.

---

## 4. Container Isolation & Verifier Hardening (`terminus2_local_harness.py`)

1. **Workspace Path Guard (`validate_workspace_inside_runs_dir`)**: Refuses to run any trial unless `workspace_dir` is strictly inside `<output_dir>/runs/`.
2. **Root Inside Container, Zero Host Bind Mounts**:
   - Containers run as `root` inside the container (matching Terminal-Bench 2 so `apt-get`, `pip install`, and system commands work) with **no `-v` host bind mount**.
   - Task seed files are copied into `/workspace` via `docker cp` at container startup, guaranteeing **zero root-owned files on the host**.
3. **Real Command Waiting up to 60 Seconds**: `send_keystrokes()` honours `duration` up to `60.0s` (`wait_sec = min(max(float(duration), 0.05), 60.0)`).
4. **Hardened Post-Loop Verifier (`run_in_container_verifier`)**:
   - Kills the agent's `tmux` server and any lingering `/workspace` processes (`tmux kill-server; pkill -9 -f /workspace`), wipes `/logs/verifier` and `/tests`, copies `/tests/test.sh` into the container, and runs `bash /tests/test.sh` unmodified with a 15-minute (`900.0s`) default timeout.
