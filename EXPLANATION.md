# Detailed Technical Guide: Regularized Recursive Self-Improvement (`rrsi_exp` v0.4.0)

This document explains the mathematical formulation, architectural design, and implementation details of our **RRSI** (`papers/rrsi.pdf`, arXiv:2609.24972) and **AIDE²** (`papers/aide2.pdf`, arXiv:2609.26457) framework for evolving the **Terminus-2** CLI agent harness.

---

## 1. The Mutable Agent Harness Genome ($H_t$)

While the underlying policy LLM (`gemini-3.8-flash`) is frozen behind an API, the **Agent Harness ($H_t$)**—implemented in `Terminus2HarnessConfig` (`src/rrsi_exp/terminus2_local_harness.py`)—exposes 5 evolvable loci mapped 1-to-1 to RRSI's component vocabulary $\mathcal{K}$:

| Terminus-2 Locus | Mapped RRSI Component (`LOCUS_TO_RRSI_COMPONENT`) | Role in Agent Execution |
| :--- | :--- | :--- |
| `system_prompt_template` | `prompt` | Exact 54-line `Terminus-2` prompt (`terminus-json-plain.txt`) with unescaped JSON examples and required `{instruction}`, `{terminal_state}`, and `{skills_section}` placeholders. |
| `completion_gate_prompt` | `control_flow` | Pre-completion verification checklist injected when the agent first sets `"task_complete": true` (requires `{terminal_output}`). |
| `summarization_prompt` | `context_mgmt` | Context compression template triggered at `summarization_turn_threshold` (default turn 20 of `max_turns=30`; requires `{history}`). |
| `observation_interceptor_code` | `output_plumbing` | Sandboxed Python function `intercept_observation(terminal_output: str, turn_idx: int) -> str` executed in an isolated `python3 -I` child process (`2.0s` timeout). |
| `skills` | `skill` | Reusable `<skill>/SKILL.md` documents materialized into `task.skills_dir` (default `<workdir>/.skills`) and advertised in `<available_skills>`. |

> **Anti-Gaming Invariant (`LOCUS_TO_RRSI_COMPONENT`)**: `candidate.edited_components` is computed **strictly and exclusively** from `detect_changed_loci(parent, candidate)` via the 1-to-1 `LOCUS_TO_RRSI_COMPONENT` dictionary. Self-reported `targeted_components` in the Proposer's JSON response are never merged into `candidate.edited_components`, preventing a proposal from claiming aliases like `"memory"` or `"subagent"` to manufacture structural novelty $\nu_t(H')$.

---

## 2. Tiered Gemini Model Routing (`gemini_tiered_client.py`)

We route each role in the RRSI loop to the appropriate Gemini model tier:

| Role | Tier | Model ID | Why This Tier? |
| :--- | :--- | :--- | :--- |
| **Rollout Policy & Summarizer** | `flash` | `gemini-3.8-flash` | High-throughput inner-loop terminal command generation (`temperature=0.1`). |
| **Pre-Rollout Leakage Critic & Simplicity Pruner** | `pro` | `gemini-3.1-pro` | Screens all 5 loci for benchmark leakage (`temperature=0.0`) and compresses redundant prompt phrasing (`temperature=0.1`). |
| **Meta-Architect Proposer** | `argon` | `gemini-4-argon` | Deep reasoning over failed trajectories and the historical edit ledger $\mathcal{L}_t$ (`temperature=0.2`). |

### API Client Safeguards
1. **Header Authentication**: Passes the API key in `x-goog-api-key` (never in URL query strings).
2. **Fail-Fast vs. Retry Separation**:
   - **Non-retryable client/configuration errors** (`HTTP 400, 401, 403, 404`) raise `LLMConfigurationError` immediately without retrying.
   - **Transient infrastructure errors** (`HTTP 429, 500, 502, 503, 504`, socket timeouts) retry with exponential backoff + jitter and raise `LLMInfrastructureError` if retries are exhausted.
   - **Automatic `thinkingConfig` Fallback**: If a model endpoint rejects `thinkingConfig` with `HTTP 400`, the client caches that capability flag and retries once without `thinkingConfig`.
3. **Thinking Headroom & Exact Token Accounting**: Adds `thinkingBudget` on top of `maxOutputTokens` (`effective_max_output = max_output_tokens + thinking_budget`) so reasoning tokens never starve the JSON response body, and reads `promptTokenCount`, `candidatesTokenCount`, `thoughtsTokenCount`, and `totalTokenCount` from `usageMetadata`.
4. **Seed Perturbation on Retry**: Perturbs `generationConfig.seed` on each retry attempt (`seed + attempt * 7919`) so a deterministic malformed output is not repeated identically across retries.

---

## 3. RRSI Algorithm 1: Regularized Proposal & Exploration (`rrsi_optimizer.py`)

### 3.1 Cosine-Annealed Atomic Edit Budget (`rrsi.pdf` Eq. 4 & 9, Table 5)
At round $r \in \{1, \dots, T\}$ (where $t = r - 1 \in \{0, \dots, T-1\}$ and $T = \text{num\_iterations}$, defaulting to $T=20$ in Table 5), the maximum number of loci a candidate $H'$ may modify relative to the incumbent $H_{\text{inc}}$ is:

$$b_t = \left\lfloor b_{\min} + (b_{\max} - b_{\min}) \cdot \frac{1}{2}\left(1 + \cos\left(\frac{\pi t}{\max(1, T - 1)}\right)\right) \right\rfloor, \quad b_{\max} = 4, \; b_{\min} = 1$$

- Early rounds allow coordinated multi-locus edits ($b_1 = 4$).
- Final rounds enforce single-component atomic edits ($b_T = 1$), both on full 20-round runs (`T=20`) and short runs (`T=5` $\to$ `[4, 3, 2, 1, 1]`).
- **Strict Pre-Application Enforcement**: `propose_candidate()` shows all 5 parent loci to `gemini-4-argon`, takes `allowed_declared_loci = set(declared_loci[:b_t])`, and applies **only** the fields listed in `allowed_declared_loci`. Unlisted fields echoed by the model are ignored.

### 3.2 Full Edit History Ledger $\mathcal{L}_t$ (`rrsi.pdf` Eq. 10, `aide2.pdf` Eq. 3)
Following RRSI Eq. 10, the Proposer is shown the structured ledger of all prior edit attempts:

$$\mathcal{L}_t = \left\{\left(t_i, l_i, h_i, d_i, \Delta \hat{S}_i, \Delta \hat{C}_i, a_i\right)\right\}_{i=1}^{N_{t-1}}$$

where $l_i \in \mathcal{K}$ is the edited component, $h_i$ is the falsifiable hypothesis (`mutation_summary`), $d_i$ is the unified diff patch, $\Delta \hat{S}_i$ is the empirical score change, $\Delta \hat{C}_i$ is the relative token cost change, and $a_i \in \{0, 1\}$ indicates whether the edit was promoted.

### 3.3 Stall Detection ($\sigma_t$) & Exploratory Allocation (`rrsi.pdf` Eq. 13)
Over a lookback window of $w = 3$ rounds, the optimizer computes the stall indicator:

$$\sigma_t = \mathbb{I}\left[\hat{S}_t - \hat{S}_{\max(0, t-w)} \le \delta\right]$$

Each round generates $m = 2$ candidate proposals. When $\sigma_t = 1$ and untried components $U_t = \mathcal{K} \setminus T_t$ remain, $m_{\text{draft}} = 1$ candidate slot is explicitly directed to explore an untried component in $U_t$.

### 3.4 Lasso / L1-Style Structural Pruning Window (`rrsi.pdf` Eq. 11 & 14)
Over the recent pruning window $n_{\text{prune}} = 4$, for each tried component $l \in T_t$, let $g_t(l)$ be the maximum score gain $\Delta \hat{S}$ achieved by edits to $l$. Components with non-positive best recent gain form the unproductive set:

$$B_t = \left\{l \in T_t : g_t(l) \le 0\right\}$$

$B_t$ is passed to the Proposer as explicit revert/simplification targets, and `prune_candidate_pre_rollout()` reverts extra edits in $B_t$ and compresses redundant gate phrasing **before** any trial rollouts run.

---

## 4. RRSI Algorithm 2: Noise-Band Acceptance Gate (`rrsi_optimizer.py`)

### 4.1 Paired Evaluation & Error Attribution
Let $\mathcal{D}_{\text{evolve}}$ be the evolve task set evaluated across $k = 2$ seeds per task.
- **External Infrastructure Errors Excluded**: If either the incumbent $H_{\text{inc}}$ or candidate $H'$ encounters an external `LLMInfrastructureError` (`HTTP 429/5xx` or network timeout after retries) on a `(task_id, seed)` pair, `compute_rrsi_acceptance_gate()` excludes that pair from **both** arms. If $> 20\%$ of pairs fail with external infrastructure errors, the candidate evaluation aborts cleanly (`rejected_infra_error`).
- **Harness/Model Validation Failures Scored as `0.0`**: If a rollout or summarizer call fails with `LLMResponseValidationError` (e.g., `finishReason="MAX_TOKENS"` or malformed JSON caused by a bloated or broken prompt edit), `run_trial()` sets `infra_error=False, passed=False, reward=0.0` so the candidate is penalized rather than excused.

### 4.2 Stability Floor & Two-Branch Admissibility (`rrsi.pdf` Eq. 5, 7, 15–17)
Let $\hat{S}(H)$ be the mean task pass rate, $S^* = \max_{0 \le j \le t} \hat{S}(H_j)$ be the best score achieved so far, $\Delta \hat{S} = \hat{S}(H') - \hat{S}(H_{\text{inc}})$, and $\Delta \hat{C} = \frac{\hat{C}(H') - \hat{C}(H_{\text{inc}})}{\hat{C}(H_{\text{inc}})}$ be the relative policy token cost change.

1. **Stability Floor (Eq. 5)**:
   $$\hat{S}(H') \ge S^* - \delta \quad (\delta = 0.017)$$
   Any candidate that drops below $S^* - \delta$ is rejected immediately (`rejected_stability_floor`).

2. **Branch A — Score Gain Clears Noise Band ($\Delta \hat{S} > \delta$, Eq. 7)**:
   The candidate is admissible if and only if its relative token growth satisfies the gain-dependent allowance:
   $$\Delta \hat{C} \le \beta_0 + \beta_1 \Delta \hat{S} \quad (\beta_0 = 0.10, \; \beta_1 = 44.5)$$

3. **Branch B — Score Change Within Noise Band ($-\delta \le \Delta \hat{S} \le \delta$, Eq. 17)**:
   When $\Delta \hat{S}$ lies inside the noise band, the candidate is admissible if and only if it reduces token cost or introduces a novel structural component $\nu_t(H')$:
   $$w_s \Delta \hat{S} - w_c \Delta \hat{C} + w_n \nu_t(H') > 0$$
   - **Paper vs. Repo Parameter Note**: `rrsi.pdf` Table 5 (p. 22) specifies $\delta = 0.017, b_{\min} = 1, b_{\max} = 4, w = 3, m_{\text{draft}} = 1, n_{\text{prune}} = 4, \beta_0 = 0.10, \beta_1 = 44.5$, and $w_s = 0.0$ for coding, while stating $w_c > 0, w_n > 0$ in Eq. 17. Our `RRSIRegularizationConfig` sets $w_c = 1.0$ and $w_n = 0.10$ as **explicit repository defaults**.

4. **Candidate Promotion & Diagnostics (Appendix E.2)**:
   Among all admissible candidates $\mathcal{A}_t$ in round $t$, the optimizer promotes $\arg\max_{H' \in \mathcal{A}_t} \hat{S}(H')$. It also logs the 10,000-resample task-clustered paired bootstrap 95% confidence interval (`compute_paired_bootstrap_ci`) and exact one-sided sign-flip permutation $p$-value as non-blocking diagnostics in `audit_log.jsonl`.

---

## 5. Container Isolation, Special `tmux` Keys & In-Container Verification

### 5.1 Root-Inside-Container Without Host Bind Mounts
Real Terminal-Bench 2 and Harbor tasks assume the container user is `root` and use task-specific working directories (`WORKDIR /app` in standard Harbor tasks like `hello-world` and `hello-skills`, `workdir = "/custom-workdir"` in `hello-workdir`, or `WORKDIR /workspace`).
- `DockerTmuxSession` runs as `root` inside the container at `task.workdir` (`-w <workdir>`) and uses `docker cp` instead of `-v` host bind mounts.
- Consequently, **zero root-owned files can ever be created on the host filesystem**, while `apt-get`, `pip install`, and service scripts inside the container work identically to Harbor.

### 5.2 Special `tmux` Key Handling & Command Waiting
- `send_keystrokes()` checks whether a command is a special `tmux` key sequence (`C-c`, `C-d`, `C-z`, `Enter`, etc., via `is_tmux_special_key`). Special keys are sent via `tmux send-keys -t <session> -- <key>` **without `-l`**, so `"C-c"` sends an actual `SIGINT` (`Ctrl+C`) to interrupt hung foreground commands (`test_tmux_ctrl_c_interrupts_hung_foreground_command`).
- Normal shell lines are sent literally via `tmux send-keys -t <session> -l -- <line>` followed by `Enter`, and `send_keystrokes` sleeps `min(max(duration, 0.05), 60.0)` seconds.

### 5.3 Tamper-Proof Post-Loop Verification
After the agent loop terminates:
1. `run_in_container_verifier()` runs `tmux kill-server` **and** iterates `/proc/[0-9]*` in pure `bash` to `kill -9` every process inside the container except PID 1 (`sleep infinity`) and the current cleanup shell `$$`—terminating any background process spawned via `nohup` or `setsid`.
2. It wipes `/logs/verifier` and `/tests` (`rm -rf /logs/verifier /tests && mkdir -p /logs/verifier /tests`) so the agent cannot pre-create `/logs/verifier/reward.txt`.
3. It copies `/tests/test.sh` and companion test files into `/tests` via `docker cp` and executes `bash /tests/test.sh` inside `task.workdir` with `timeout=task.verifier_timeout_sec` (default `900.0s`).
