# Detailed Technical & Mathematical Explanation: RRSI + $\text{AIDE}^2$ on `Terminus-2`

This document provides the complete mathematical formulation, statistical proofs, security architecture, and module-by-module implementation reference for the `rrsi_exp` repository.

> For a quick 5-minute mental model, start with [`OVERVIEW.md`](./OVERVIEW.md). For the point-by-point verification of the Claude Opus 5.5 audit fixes, see [`docs/OPUS_REVIEW_REMEDIATION.md`](./docs/OPUS_REVIEW_REMEDIATION.md).

---

## 1. Problem Formulation: API-Only Agent Harness RSI

Let $\pi_\theta$ be a frozen frontier LLM accessed strictly via an inference API (`gemini-3.8-flash`), where the model parameters $\theta$ cannot be updated via gradient descent. An **Agent Harness** $H \in \mathcal{H}$ wraps $\pi_\theta$ to form a composite terminal policy $\Pi(\cdot \mid \theta, H)$ interacting with a containerized Linux environment $\mathcal{E}$ (`tmux` inside Ubuntu 24.04 Docker containers) over a distribution of CLI tasks $\mathcal{D}$.

In `Terminus-2` ([`terminus2_local_harness.py`](./src/rrsi_exp/terminus2_local_harness.py)), the harness genome $H_t$ is parameterized as a 5-tuple of discrete structural loci:

$$H_t = \bigl(P_{\text{sys}}^{(t)},\; P_{\text{gate}}^{(t)},\; P_{\text{sum}}^{(t)},\; \Phi_{\text{obs}}^{(t)},\; \mathcal{S}_{\text{skills}}^{(t)}\bigr)$$

where:
1. $P_{\text{sys}}^{(t)}$ (`system_prompt_template`): The root prompt template governing JSON action formatting (`analysis`, `plan`, `commands`, `task_complete`) and command batching. Must preserve `{instruction}` and `{terminal_state}`.
2. $P_{\text{gate}}^{(t)}$ (`completion_gate_prompt`): The two-step completion confirmation gate injected when the policy first proposes `"task_complete": true`. Must preserve `{terminal_output}`.
3. $P_{\text{sum}}^{(t)}$ (`summarization_prompt`): Instructions for the context-compression subagent triggered when cumulative prompt tokens exceed `summarization_token_threshold`, while preserving the anchor task instruction, JSON schema specification, and `<available_skills>`.
4. $\Phi_{\text{obs}}^{(t)}$ (`observation_interceptor_code`): A pure Python transformation `intercept_observation(output: str, turn: int, history: list[dict]) -> str` that inspects incremental `tmux` terminal output before returning it to the policy. Statically validated via `ast.parse()` against a strict blocklist (`FORBIDDEN_AST_NAMES`) and executed in an isolated child subprocess (`python3 -I`) with a hard `2.0s` timeout.
5. $\mathcal{S}_{\text{skills}}^{(t)}$ (`skills`): A bounded library of `<skill>/SKILL.md` documents ($|\mathcal{S}_{\text{skills}}^{(t)}| \le K_{\max}$) materialized into `/workspace/.skills/` inside the container and indexed via `<available_skills>` XML.

---

## 2. Three-Split Separation & Blind Proposer History ($\text{AIDE}^2$)

To prevent adaptive overfitting across $K$ evolutionary iterations, the benchmark cohort is partitioned into three disjoint splits ([`benchmark_tasks.py`](./src/rrsi_exp/benchmark_tasks.py)):

$$\mathcal{T} = \mathcal{T}_{\text{train}} \;\sqcup\; \mathcal{T}_{\text{sel}} \;\sqcup\; \mathcal{T}_{\text{test}}$$

1. **Public Train Split ($\mathcal{T}_{\text{train}}$)**: Rollout trajectories, terminal outputs, and verifier error messages are visible to the Proposer (`gemini-4-argon`) and used for Leave-One-Out (LOO) locus ablation.
2. **Private Selection Split ($\mathcal{T}_{\text{sel}}$)**: Evaluated over $S$ paired seeds per task inside the Selector Gate. **Crucially, Selection scores and $\Delta$ values are strictly hidden from the Proposer.** The history passed to the Proposer (`blind_proposer_history` in [`rrsi_optimizer.py`](./src/rrsi_exp/rrsi_optimizer.py)) contains only public Train scores, `accepted: bool`, and a coarse `outcome_category` enum:
   $$\text{outcome\_category} \in \bigl\{\texttt{accepted},\; \texttt{rejected\_leakage\_critic},\; \texttt{rejected\_placeholder\_or\_syntax},\; \texttt{rejected\_token\_budget},\; \texttt{rejected\_selection\_gate}\bigr\}$$
3. **Held-Out Test Split ($\mathcal{T}_{\text{test}}$)**: Never touched during evolution; evaluated once after iteration $K$ to measure true Out-of-Distribution (OOD) generalization gain.

---

## 3. Proposal Regularization (RRSI)

### 3.1 Temporally Annealed Edit Budget $k_t$

Simultaneously mutating all 5 harness loci produces high-variance, destructive proposals and makes credit assignment impossible. At iteration $t \in \{1, \dots, K\}$, the Proposer may modify at most $k_t$ loci:

$$\|H_{\text{cand}} - H_{\text{inc}}\|_0 \le k_t = \max\Bigl(k_{\min},\; \bigl\lfloor k_0 \cdot \gamma^{t-1} \bigr\rfloor\Bigr)$$

With defaults $k_0 = 3$, $k_{\min} = 1$, and $\gamma = 0.85$ ([`RRSIRegularizationConfig.edit_budget_at`](./src/rrsi_exp/rrsi_optimizer.py)), early iterations allow broader coordinated edits ($k_1 = 3, k_2 = 2, k_3 = 2$) while later iterations anneal to single-locus surgical refinements ($k_t = 1$). Any proposed edit to a locus $l \notin \mathcal{L}_{\text{allowed}}^{(t)}$ is masked out before evaluation.

### 3.2 UCB1 Locus Exploration (Credited Strictly to Changed Loci)

To balance exploiting high-leverage loci against exploring under-tested loci, the $k_t$ allowed loci $\mathcal{L}_{\text{allowed}}^{(t)}$ are selected by ranking all $l \in \{1, \dots, 5\}$ via Upper Confidence Bound (UCB1):

$$\text{UCB}_l(t) = \frac{G_l(t)}{\max(1, N_l(t))} + c_{\text{ucb}} \sqrt{\frac{\ln\bigl(\sum_{j=1}^5 N_j(t) + 6\bigr)}{N_l(t) + 1}}$$

where $N_l(t)$ and $G_l(t)$ are incremented **only** when locus $l$ was actually modified in the post-prune candidate (`detect_changed_loci(parent, candidate)`).

---

## 4. Selection Regularization (RRSI + $\text{AIDE}^2$)

### 4.1 Stage 1: Pre-Rollout Integrity & 5-Locus Leakage Critic (Fail-Closed)

Before spending **a single Docker rollout** on $\mathcal{T}_{\text{train}}$ or $\mathcal{T}_{\text{sel}}$:

1. **Placeholder & AST Security Check ([`validate_harness_integrity`](./src/rrsi_exp/terminus2_local_harness.py))**: Verifies `{instruction}` and `{terminal_state}` exist in $P_{\text{sys}}$, `{terminal_output}` exists in $P_{\text{gate}}$, and $\Phi_{\text{obs}}$ passes `ast.parse()` with zero imports or forbidden identifiers.
2. **Deterministic Leakage Scanner ([`scan_deterministic_leakage`](./src/rrsi_exp/rrsi_optimizer.py))**: Scans all newly added text across all 5 loci against a blocklist of task IDs, setup/verifier filenames, and `forbidden_leak_tokens` across all splits. Any match immediately assigns $\mathcal{C}_{\text{leak}}(H_{\text{cand}}) = 1.0$.
3. **LLM Anti-Leakage Critic ([`run_pre_rollout_critic`](./src/rrsi_exp/rrsi_optimizer.py))**: `gemini-3.1-pro` (with enforced `CRITIC_RESPONSE_SCHEMA`) inspects the unified diff and full snapshot of **all 5 loci**. If the Critic call fails or omits `leakage_score`, it **fails closed** ($\mathcal{C}_{\text{leak}} = 1.0$).
4. **Hard Pre-Rollout Gate**: If $\mathcal{C}_{\text{leak}}(H_{\text{cand}}) > \tau_{\text{leak}} = 0.20$, the candidate is rejected immediately with **0 container episodes executed**.

### 4.2 Stage 2: Leave-One-Out (LOO) Locus Ablation Pruner

When a candidate modifies $|\mathcal{L}_{\text{changed}}| \ge 2$ loci and achieves positive score $R_{\text{train}}(H_{\text{cand}}) > 0$ on $\mathcal{T}_{\text{train}}$, [`apply_pruner_and_leave_one_out_ablation()`](./src/rrsi_exp/rrsi_optimizer.py) measures the marginal utility of each edited locus $l \in \mathcal{L}_{\text{changed}}$ by constructing the ablated harness $H_{\text{cand}}^{\setminus \{l\}}$ (reverting locus $l$ to $H_{\text{inc}}$):

$$\text{If } R_{\text{train}}\bigl(H_{\text{cand}}^{\setminus \{l\}}\bigr) \ge R_{\text{train}}(H_{\text{cand}}), \quad \text{revert locus } l \leftarrow H_{\text{inc}}(l)$$

The unified diff `.patch` file (`diffs/H{i}_to_H{j}.patch`) is saved **after** pruning and ablation so the patch artifact matches the exact candidate evaluated on Selection.

### 4.3 Stage 3: Task-Clustered Paired Statistical Gate on $\mathcal{T}_{\text{sel}}$

Pooling across $M \times S$ task-seed pairs treats seeds of the same task as independent tasks (pseudo-replication), artificially shrinking the standard error by $\sim\sqrt{S}$ and inflating Type-I false promotion rates to 8–17% per round. Furthermore, caching the incumbent's score across rounds introduces winner's-curse bias and API drift.

To fix both issues, [`compute_task_clustered_gate()`](./src/rrsi_exp/rrsi_optimizer.py):

1. **Paired Batch Re-Evaluation**: Evaluates both $H_{\text{inc}}$ and $H_{\text{cand}}$ in the same batch across all $(j, s) \in \mathcal{T}_{\text{sel}} \times \{0, \dots, S-1\}$ with explicit `seed = base_seed + s`.
2. **Task-Level Clustering**: Averages over seeds $S$ within each task $j \in \{1, \dots, M\}$ ($M = |\mathcal{T}_{\text{sel}}|$) first:

$$d_j = \frac{1}{S} \sum_{s=0}^{S-1} \Bigl(g_{\text{cand}}(j, s) - g_{\text{inc}}(j, s)\Bigr), \qquad \bar{d} = \frac{1}{M} \sum_{j=1}^{M} d_j$$

3. **Complexity-Regularized Gain**: Subtracts the structural complexity penalty $\Delta \Omega_{\text{comp}} = \Omega_{\text{comp}}(H_{\text{cand}}) - \Omega_{\text{comp}}(H_{\text{inc}})$:

$$\Delta_{\text{reg}} = \bar{d} - \lambda_{\text{comp}} \cdot \Delta \Omega_{\text{comp}}$$

4. **Task-Clustered Standard Error & Non-Zero Floor**: Computes the between-task standard error with $M - 1$ degrees of freedom and applies a strict non-zero floor $\delta_{\min} = 0.05$ (so $\mathrm{SE}_{\text{task}} = 0$ at low temperature never auto-accepts tiny noise):

$$\mathrm{SE}_{\text{task}} = \sqrt{\frac{\sum_{j=1}^{M} (d_j - \bar{d})^2}{M(M - 1)}}, \qquad \text{Margin}_{\text{eff}} = \max\Bigl(t_{1 - \alpha_{\text{iter}},\, M-1} \cdot \mathrm{SE}_{\text{task}},\; \delta_{\min}\Bigr)$$

where $\alpha_{\text{iter}} = \alpha_{\text{FWER}} / K$ applies Bonferroni family-wise error control across $K$ iterations.

5. **Exact One-Sided Sign-Flip Permutation Test**: Over the $M_{\neq 0}$ non-zero task differences $\{d_j : |d_j| > 0\}$, computes the exact sign-flip permutation $p$-value:

$$p_{\text{perm}} = \frac{1}{2^{M_{\neq 0}}} \sum_{\sigma \in \{-1, +1\}^{M_{\neq 0}}} \mathbb{I}\!\left[\sum_{j} \sigma_j |d_j| \ge \sum_{j} d_j\right]$$

For production evolution ($M \ge 10$), a candidate is promoted if and only if $\Delta_{\text{reg}} > \text{Margin}_{\text{eff}}$, $p_{\text{perm}} \le \alpha_{\text{iter}}$, at least `min_improved_tasks` improved, and mean policy tokens stay within the calibrated token cap.

---

## 5. Container Sandbox & In-Container Verification Security

In [`terminus2_local_harness.py`](./src/rrsi_exp/terminus2_local_harness.py), every trial episode runs inside an isolated Docker container (`rrsi-terminus2-sandbox:latest`) with strict host isolation:

1. **Non-Root Container Execution**: Launched with `--user $(id -u):$(id -g)`, `-e HOME=/workspace`, `sleep infinity`, UUID container names, and `--label rrsi.managed=true`. Host bind-mounts in `runs/` are never polluted with root-owned files.
2. **Post-Loop In-Container Verifier ([`run_in_container_verifier`](./src/rrsi_exp/terminus2_local_harness.py))**:
   - While the agent loop is running, `/workspace` contains **only** the task's initial `setup_files`. Zero test scripts exist inside the container during the episode, making test inspection or test tampering impossible.
   - After the agent loop finishes (and **before** `session.kill()`), the runner copies `verifier_test_sh` (`test.sh`) and `verifier_files` into `/tmp/rrsi_tests/` inside the container, executes `bash /tmp/rrsi_tests/test.sh` **inside the container**, reads `/tmp/rrsi_logs/verifier/reward.txt`, and maps the output to a strictly binary reward $g \in \{0.0, 1.0\}$. Agent-written code is **never** executed on the host.

---

## 6. Walkthrough of the Verification Run (`audit_log.jsonl`)

> **Important Note on Offline Smoke-Test Mode vs. Live Gemini API Mode**:
> When `GEMINI_API_KEY` is unset, `rrsi-run --mode demo` uses [`SimulatedTieredGeminiResponder`](./src/rrsi_exp/benchmark_tasks.py) (an explicit deterministic test fixture) to verify the Docker container lifecycle, Leave-One-Out Ablation Pruner, Pre-Rollout Leakage Critic, and Task-Clustered Selection Gate end-to-end. To measure real empirical gains with live models, export `GEMINI_API_KEY` and run `.venv/bin/rrsi-run --mode pilot` followed by `--mode evolve`.

In the 2-iteration verification run ([`audit_log.jsonl`](./audit_log.jsonl)):

| Metric / Field | Iteration 1 (`H0 -> H1`) | Iteration 2 (`H1 -> H2`) |
| :--- | :--- | :--- |
| **Annealed Edit Budget $k_t$** | `3` | `2` |
| **Allowed Loci** | `['completion_gate_prompt', 'observation_interceptor_code', 'skills']` | `['completion_gate_prompt', 'observation_interceptor_code']` |
| **LOO Ablated Loci** | `['observation_interceptor_code', 'skills']` | `[]` *(rejected pre-rollout)* |
| **Final Changed Loci** | `['completion_gate_prompt']` | `['completion_gate_prompt', 'observation_interceptor_code']` |
| **Leakage Critic $\mathcal{C}_{\text{leak}}$** | `0.00` (Pass) | **`1.00` (Fail > `0.20` — Caught Pre-Rollout!)** |
| **Train Split Score (Public)** | `0.00 -> 1.00` | `1.00 -> 0.00` *(0 rollouts run)* |
| **Selection Split Score (Private)** | `0.00 -> 1.00` | `0.00 -> 0.00` *(0 rollouts run)* |
| **Task-Clustered Diff $\bar{d}$** | `+1.000` ($\Delta_{\text{reg}} = +0.9971 > 0.050$) | `+0.000` |
| **Mean Policy Tokens** | `4617.5` (Cap `6000.0`) | **`0.0` (Blocked before any rollouts!)** |
| **Decision & Outcome Category** | **`ACCEPTED`** (`accepted`) | **`REJECTED`** (`rejected_leakage_critic`) |

- **Iteration 1 (`H0 -> H1`)**: The Proposer suggests edits to `completion_gate_prompt`, `observation_interceptor_code`, and `skills`. The **Leave-One-Out Ablation Pruner** tests reverting each locus on `T_train`, discovers that `completion_gate_prompt` alone achieves `1.00` on `T_train`, and prunes `observation_interceptor_code` and `skills` before saving [`diffs/H0_to_H1.patch`](./diffs/H0_to_H1.patch). On the private Selection split (`ini_to_json_migrator` and `csv_revenue_reconciler` $\times$ 3 seeds), `H1` improves both tasks from `0.00` to `1.00` ($\Delta_{\text{reg}} = +0.9971$) and is promoted.
- **Iteration 2 (`H1 -> H2`)**: The Proposer attempts to hardcode Train filenames (`summary.json`, `calc_metrics.py`) and `/api/v1/auth`. The **Pre-Rollout Deterministic + LLM Leakage Critic** catches the leak immediately ($\mathcal{C}_{\text{leak}} = 1.00$) and rejects `H2` **before launching any Train or Selection containers** (`mean_policy_tokens = 0.0`).
- **Held-Out Test Split (`sqlite_etl_repair`)**: Baseline `H0` scores `0.00` (fails to filter negative `latency_ms`), whereas Champion `H1` scores `1.00` inside the in-container verifier, and exports the validated Harbor bundle [`exports/denigma_sqlite_etl_repair_H1.zip`](./exports/denigma_sqlite_etl_repair_H1.zip).
