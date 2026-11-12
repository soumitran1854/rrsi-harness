# Contract-Based RRSI Architecture & Why 5 vs. 9 Editable Components

This document answers two central architectural questions:
1. **How are the Agent Harness (`harnesses/terminus2_base/`) and the RRSI Engine (`src/rrsi_exp/`) separated via an agreed contract so future harnesses can plug right in?**
2. **Why does the RRSI paper (`arXiv:2609.24972`) list a 9-component vocabulary $\mathcal{K}$, while `terminus2_base` exposes 5 physical editable folders?**

---

## Part 1: Why 5 Editable Components in `terminus2_base` vs. 9 in the RRSI Paper?

### 1.1 Where the "9 Components" Come From in RRSI (`arXiv:2609.24972`)
In Section 3.4 & Appendix C (Eq. 12 & Eq. 15), RRSI defines a **cross-domain taxonomy $\mathcal{K}$ of 9 component categories** so one single algorithm can describe edits across **three very different base harnesses** evaluated in the paper:
- **Coding harness** (a heavier tool-calling coding scaffold with custom client tools, subagent delegation, and persistent memory files),
- **Deep-Research / Web-Search harness** (planner/reader subagents + note memory), and
- **Mathematical Reasoning harness**.

Those 9 abstract categories in $\mathcal{K}$ are:
1. `prompt` *(non-structural)*
2. `control_flow` *(non-structural)*
3. `config` *(non-structural)*
4. `output_plumbing` *(non-structural)*
5. `context_mgmt` *(non-structural)*
6. `client_tool` *(structural)*
7. `skill` *(structural)*
8. `memory` *(structural)*
9. `subagent` *(structural)*

### 1.2 Why Open-Source `Terminus-2` Natively Maps to 5 Physical Editable Components
As detailed in [`TERMINUS2_ORIGINAL_HARNESS_EXPLAINED.md`](TERMINUS2_ORIGINAL_HARNESS_EXPLAINED.md), open-source **`Terminus-2`** (`laude-institute/harbor`) is intentionally a **minimalist terminal-native harness**:
- Instead of Python tool-schema wrappers (`client_tool`), the agent types directly into a real `tmux` bash shell (and can create CLI scripts inside `.skills/`).
- Instead of a cross-episode vector database (`memory`), reusable procedural knowledge is stored as `<skill_name>/SKILL.md` (`skill`).
- Instead of general multi-worker orchestration (`subagent`), `Terminus-2` uses subagents specifically inside its 3-step QA context compaction (`context_mgmt`).
- And runtime resource bounds (`max_turns`, `max_trial_tokens`, `model_name`, `temperature`) are **frozen experimental constants** so a candidate harness cannot "cheat" the benchmark by doubling its token budget or swapping to a larger model!

Therefore, mapping `Terminus-2` cleanly and **1-to-1** onto its 5 genuine physical loci gives:

| Physical Folder in `harnesses/terminus2_base/editable/` | Locus ID | RRSI Category ($\in \mathcal{K}$) | What Evolves Here |
| :--- | :--- | :--- | :--- |
| `1_prompt/system_prompt.txt` | `system_prompt` | `prompt` | Main `terminus-json-plain.txt` instructions & JSON batching strategy |
| `2_control_flow/completion_gate.txt` | `completion_gate` | `control_flow` | 2-turn `task_complete` confirmation & pre-exit bash verification checklist |
| `3_output_plumbing/interceptor.py` | `output_interceptor` | `output_plumbing` | Sandboxed `intercept_observation(terminal_output, turn_idx)` filter |
| `4_context_mgmt/summarizer_prompts.json` | `summarizer_prompts` | `context_mgmt` | 3-step subagent QA handoff compaction prompts |
| `5_skills/<skill_name>/SKILL.md` | `skills` | `skill` *(structural)* | Reusable procedural CLI playbooks staged into `<workdir>/.skills/` |

**Important Extensibility Benefit:** Because `src/rrsi_exp/contracts.py` defines the full 9-component `RRSI_COMPONENTS` vocabulary, if you later plug in a **second harness** (e.g., `harnesses/swe_tool_harness/`) that *does* have `client_tool`, `memory`, or `subagent` folders, it simply declares up to all 9 `EditableComponentSpec` items in `editable_components()` and `rrsi_exp` evolves all of them automatically!

---

## Part 2: The Agreed `AgentHarness` Contract (`src/rrsi_exp/contracts.py`)

To keep `rrsi_exp` 100% independent from any specific harness implementation, every harness package lives in its own folder (`harnesses/<harness_name>/`) and exposes `create_harness(package_dir: Path) -> AgentHarness` in `harness.py`:

| Contract Method on `AgentHarness` | Purpose |
| :--- | :--- |
| `editable_components() -> Sequence[EditableComponentSpec]` | Declares editable loci (`locus_id`, `rel_path`, `rrsi_component`, schema description) |
| `validate_editable_state(editable_dir)` | Pre-rollout check of placeholders, JSON validity, and Python AST safety |
| `serialize_editable_state(editable_dir)` | Exports current editable state as JSON for RRSI's Proposer & Leakage Critic |
| `apply_edits(parent_dir, target_dir, proposal, allowed_loci)` | Clones parent state, applies at most $b_t$ allowed loci, and returns `actually_changed_loci` |
| `revert_locus(candidate_dir, parent_dir, locus_id)` | Helper to restore any single locus from a parent snapshot |
| `solve(instruction, sandbox, llm, editable_dir, ...)` | Runs the harness's own loop inside `sandbox` (enforcing `timeout_sec`) and returns a `RolloutArtifact` |

Meanwhile, **`src/rrsi_exp/`** owns everything outside the harness rollout:
1. Container lifecycle, hard wall-clock deadlines, & post-rollout `tests/verify.sh` grading (`sandbox.py`).
2. Stateless LLM transport, `MAX_TOKENS` token accounting, per-trial HTTP `400` isolation, & **Task-Sticky Standby Reserve API Key Failover** (`llm_client.py`).
3. Cached batched `pro`-tier Trajectory Analyst (`F_t`), Proposer (`argon`), Optional Simplicity Pruner (`pro`, off by default), Pre-Rollout Integrity + No-Op + Evolve-Only Leakage Critic (`pro`), RRSI Algorithm 2 Gate, per-round state snapshots (`rounds/round_XX/slot_Y_HZ/editable/`, `champion_editable/`), checkpoints, and blind held-out test evaluation (`rrsi_optimizer.py`).

---

## Part 3: Schedule, Calibration, & Runtime Design Decisions

### 3.1 Cosine Atomic Edit Budget Schedule (`compute_cosine_edit_budget`)
Per RRSI Eq. 4 & Eq. 9, the atomic edit budget $b_t$ uses `floor` discretization over $t \in \{1, \dots, T\}$ with $b_{\min} = 1, b_{\max} = 4$:

$$b_t = \left\lfloor b_{\min} + (b_{\max} - b_{\min}) \cdot \frac{1}{2}\left(1 + \cos\frac{\pi (t - 1)}{T - 1}\right) \right\rfloor$$

- At **$T = 10$ rounds**, this yields the intentional front-loaded exploration-to-refinement schedule **`[4, 3, 3, 3, 2, 2, 1, 1, 1, 1]`** (early multi-component exploration in Round 1, coordinated 2–3-component edits in Rounds 2–6, and single-component fine-tuning in Rounds 7–10).

### 3.2 Cohort-Scaled Acceptance Gate (`delta`, `beta_1`, Within-Band `Delta S >= 0`)
RRSI Table 5 reports $\delta = 0.017$ and $\beta_1 = 44.5$ for $N_{\text{trials}} = 89 \times 2 = 178$ trials ($\delta \approx 3 / 178$, $\beta_1 = 0.25 \times 178$). To preserve exact trial-level semantics across any cohort size $N_{\text{trials}} = |D_{\text{evolve}}| \times k$:
- **Cost-Gain Slope (`beta_1`)**: Auto-scales as **`beta_1 = 0.25 * N_trials`** (i.e., $+25\%$ relative total-token allowance per $+1$ net trial pass; $\beta_1 = 5.0$ at $10 \times 2 = 20$ trials, $\beta_1 = 44.5$ at $178$ trials), unless overridden via `--beta1`.
- **Noise Band (`delta`)**: Calibrated from a **`2k`-seed (`>= 4` seeds) pilot** (`rrsi-run --mode pilot`) as the **90th percentile** of the one-sided null $\Delta S = S_B - S_A$ between two disjoint $k$-seed $H_0$ halves, with a hard floor of **`2 / N_trials`** ($\ge 0.10$ at $20$ trials). Never calibrated from a 1-vs-1 split of a 2-seed training run. Note that `--mode pilot` executes in `runs/pilot_h0__H0__*` and `--mode train` evaluates baseline $H_0$ **independently** in `runs/train__H0__*` (while validating `pilot.eval_seeds_k == len(selection_seeds)` unless `--noise-band-delta` is explicitly overridden), keeping $S(H_0)$ statistically unconditioned on the pilot realization.
- **Within-Noise-Band Non-Degradation (`Eq. 17`)**: In the within-band branch ($\Delta S \le \delta$), candidates must satisfy **`Delta S >= 0`** in addition to positive within-band utility ($-w_c \Delta C + w_n \nu_t > 0$), preventing cheaper or structurally novel candidates that degrade pass rate ($\Delta S < 0$) from slipping inside a wider small-cohort $\delta$.
- **Total Token Cost (`Delta C`)**: Computed over `total_tokens` (`policy_tokens + subagent_tokens`, including tokens billed on `MAX_TOKENS` turns/retries) so compaction subagent overhead is fully accounted for.

### 3.3 Context Compaction Fidelity (`proactive_summarization_threshold = 8000`) & `max_turns = 30` Budget Cap
- **Upstream Compaction Trigger Only (`summarization_turn_threshold = 0`)**: Matching upstream Harbor (`terminus_2.py:1171-1195`), proactive 3-step QA summarization runs **only** when free context drops below `proactive_summarization_threshold = 8000` tokens (measured using API-calibrated message token counts from prior turns), with **no** artificial turn-count trigger. If proactive summarization fails, `Terminus2AgentLoop` logs the warning and continues with `messages` untouched (matching upstream rather than slicing history).
- **Upstream `ContextLengthExceededError` Recovery Ladder**: Matching `terminus_2.py:1228-1300`, if a rollout turn exceeds the model's context limit (`LLMContextOverflowError`), `Terminus2AgentLoop` unwinds the most recent `(user, assistant)` pairs until `>= 4000` tokens are free, then runs a 3-tier recovery ladder: (1) full 3-step QA summary (`_summarize`), (2) short summary (`"Briefly continue this task..."` with the last `1000` chars of the `tmux` screen), or (3) `instruction + last 1000 chars of screen`, scoring the trial as failed (`hit_token_cap = True`, `reward = 0.0`) **only** if every fallback fails.
- **30-Turn Episode Cap vs. Upstream Unlimited Default**: Upstream Harbor sets `max_episodes = 1_000_000` (effectively unbounded), whereas `rrsi_exp` sets **`max_turns = 30`** (configurable via `--max-turns`) as an intentional compute-budget cap per trial across 10-round evolution runs. Note that with `max_turns = 30` and a `128k` context window, compaction will rarely fire unless terminal outputs are very dense, and a 30-turn ceiling can push harder multi-step tasks toward a floor effect compared to unlimited episodes.

### 3.4 Upstream Harbor `tmux` Shell Mode (`bash --login`)
Verified against upstream Harbor (`harbor/agents/terminus_2/tmux_session.py:402`), `TmuxSession.start()` launches `'bash --login'` when running inside `DockerSandbox` (`sandbox.is_docker == True`) so container `/etc/profile` and login `PATH` entries (`conda`, `uv`, `cargo`, `nvm`) load identically to Terminal-Bench 2.0, while keeping `'bash --norc --noprofile'` on `HostSubprocessSandbox` so local unit tests never source developer host dotfiles.

---

## Part 4: Complete End-to-End RRSI Execution Pipeline & Reliability Safeguards

Below is the exact operational pipeline executed by `rrsi-run` so you can walk through every stage with full engineering precision:

```mermaid
flowchart TD
    P["Stage 0: 2k-Seed Pilot (--mode pilot)<br/>Calibrate 90th-pct null delta >= 2/N_trials<br/>Check 20-60% H0 pass rate & >=3 mixed tasks"] --> H0["Stage 1: Independent Train H0 (--mode train)<br/>Verify pilot eval_seeds_k == len(selection_seeds)<br/>Evaluate H0 on D_evolve -> set floor S* = S(H0)"]
    H0 --> FT["Stage 2: Cached Trajectory Analyst (pro)<br/>Digest all train trials (first 2 + last 6 turns)<br/>Extract per-task & systemic failure modes F_t"]
    FT --> PROP["Stage 3: Regularized Proposer (argon)<br/>Inputs: H_t, F_t, clean ledger L_t + older summary,<br/>cosine budget b_t, stall E_t, pruning targets B_t"]
    PROP --> PRE["Stage 4: Pre-Rollout Screening (m=2 slots)<br/>1. Enforce <= b_t changed loci<br/>2. Optional Simplicity Pruner (off by default)<br/>3. No-Op Empty-Diff Guard & AST/Schema Validation<br/>4. Boundary-Aware D_evolve Leakage Scanner + Critic (pro)"]
    PRE --> ROLL["Stage 5: Isolated Docker Rollout & Verifier<br/>- Content-hashed cache_fingerprint<br/>- Sticky API key rotation + mid-turn failover<br/>- Cross-thread backoff-aware watchdog<br/>- Upstream overflow recovery ladder vs API 400 -> infra<br/>- Post-rollout verify.sh -> reward & logs"]
    ROLL --> GATE["Stage 6: RRSI Algorithm 2 Selection Gate<br/>- Drop infra pairs (abort if >20% infra)<br/>- Floor: S_hat >= S* - delta<br/>- Above-band (Delta S > delta): Delta C <= beta_0 + beta_1*Delta S<br/>- Within-band (0 <= Delta S <= delta): -w_c*Delta C + w_n*nu_t > 0"]
    GATE --> CKPT["Stage 7: Ledger & Checkpoint Update<br/>- Append valid rollout candidates to L_t<br/>- Update champion_editable/ & S*<br/>- Persist delta, beta_0, beta_1 in latest_state.json"]
    CKPT -->|Next Round t+1..T| FT
    CKPT --> TEST["Stage 8: Blind Held-Out Test (--mode test)<br/>Compare archived H0 vs Champion H* on unseen D_test<br/>Report win/tie/loss, Delta C, & 95% paired bootstrap CI"]
```

### 4.1 Stage-by-Stage Deep Dive

1. **Pre-Flight Tier Connectivity & `2k`-Seed Pilot (`--mode pilot`):**
   - Before spinning up any Docker container, `GeminiTieredRouter.verify_tier_connectivity()` sends a minimal 1-token check to each active tier (`flash`, `pro`, `argon`) so invalid API keys or deprecated model IDs fail in `< 2s`.
   - `--mode pilot --seeds k` runs `max(4, 2*k)` seeds of unmodified `H0` on `D_evolve`, enumerates disjoint `k`-vs-`k` seed splits, sets $\delta = \max(2 / N_{\text{trials}}, Q_{0.90}(\Delta S_{\text{null}}))$, saves `<output_dir>/pilot_calibration.json`, and checks task difficulty (`20–60%` pass rate + `>= 3` mixed-variance tasks).
   - When `--mode train --seeds k` starts, it verifies `pilot.eval_seeds_k == k` (refusing mismatched seed counts unless `--noise-band-delta` is explicitly overridden) and evaluates `H0` **independently** under `runs/train__H0__*`.

2. **Batched `pro`-Tier Trajectory Analyst (`F_t`) with Incumbent Caching:**
   - Rather than feeding raw truncated `pytest` logs directly to the Proposer, `_run_trajectory_analyst()` builds a compact trajectory digest for **every** training trial (`passed` and `failed`): `first 2 + last 6` turns (`{"omitted_turns": N}` in between), each containing `plan` (`150` chars), up to `3` commands (`120` chars), state flags (`parse_error`, `pending_completion_gate`, `summarization_triggered`), and a `200`-char head+tail `terminal_snippet`, plus `verifier_tail`.
   - A single batched `pro` call synthesizes per-task behavioral failure root causes (e.g., premature completion without running tests, background hang, context overflow) and cross-task systemic patterns.
   - Cached in `analyst_cache.json` keyed by `(incumbent_editable_hash, train_trial_set_signature)` so if Round `t` rejects all candidates (`H_{t+1} == H_t`), Round `t+1` reuses `F_t` with zero extra `pro` API calls. Also paired with **task-stratified round-robin** raw failure snippets (`max_failure_snippets = 20`) so every failing task is represented.

3. **Clean Evidence Ledger (`L_t`), Older-History Summarization, & Pruning Context (`B_t`):**
   - **Zero Ledger Pollution:** `edit_history` (`L_t`) records **only** candidates that actually ran rollouts and completed a valid gate comparison. Pre-rollout rejections (`rejected_leakage`, `rejected_noop`, `rejected_validation`) and infra-aborted rollouts (`rejected_infra_error`) are kept out of `L_t` (logged separately in `pre_rollout_warnings[-6:]`), keeping tried-set $\mathcal{T}_t$, untried-set $\mathcal{U}_t$, and rolling max gain $g_t(\ell)$ uncorrupted.
   - **Per-Component History Compression:** The Proposer sees the 12 most recent `L_t` records verbatim plus `older_history_by_component` (evaluation count, accepted count, best/last $\Delta S$, mean $\Delta C$, last outcome) aggregated across all earlier rounds.
   - **Structured Pruning Targets (`B_t`):** For any tried component whose rolling 4-round max gain satisfies $g_t(\ell) \le 0$, the Proposer receives $g_t(\ell)$ alongside the actual previously accepted diffs on $\ell$ so it can cleanly simplify or revert unproductive additions rather than guessing.

4. **Pre-Rollout Screening Order (Zero Wasted Docker Rollouts):**
   - **Budget Cap:** `apply_edits()` enforces at most $b_t$ modified loci.
   - **Simplicity Pruner (Off by Default):** Disabled by default (`--enable-simplicity-pruner` to opt in) so an aggressive `pro` pass cannot silently strip `argon`'s edits before testing.
   - **No-Op Empty-Diff Guard:** Any candidate whose applied state produces an empty diff against `H_t` (`not actually_changed_loci` or empty `diff_vs_parent.patch`) is immediately rejected (`rejected_noop`) before any container starts.
   - **AST & Contract Validation:** Verifies required prompt placeholders (`{instruction}`, `{terminal_state}`), JSON keys, and `interceptor.py` AST safety (blocking dangerous imports/syscalls and smoke-testing `intercept_observation` inside `python3 -I`).
   - **Boundary-Aware Evolve-Only Leakage Critic:** Deterministic word-boundary regex `(?<![a-z0-9_])token(?![a-z0-9_])` scans **only `D_evolve`** task IDs and `leak_tokens` (never `D_test`!), followed by the fail-closed `pro` diff critic inspecting only `diff_vs_parent.patch`.

5. **Container Rollout & Fault-Isolation Engineering:**
   - **Content-Hashed Trial Cache (`cache_fingerprint`):** Every cached `trial_result.json` embeds a 16-hex SHA-256 fingerprint of `editable_dir` contents + harness/sandbox runner code; mismatched fingerprints invalidate stale cache entries automatically, and `--fresh` wipes all prior run state (`runs/`, `rounds/`, `checkpoints/`, `champion_editable/`, logs).
   - **Cross-Thread Backoff-Aware Deadlines (`TrialBackoffTracker`):** API `429`/`5xx` retry and key-cooldown sleeps are tracked in a thread-safe `TrialBackoffTracker` (including live mid-sleep elapsed tracking via `_inflight_start`) visible to both the trial loop (`_effective_deadline()`) and `sandbox.py`'s `threading.Timer` hard watchdog (`_on_solve_watchdog`). Rate-limit sleeps extend the deadline (up to `+max(120s, task.timeout_sec)`); if a trial still times out after backoff exceeded `20%` of `task.timeout_sec`, it is marked `infra_error = True` rather than penalizing the harness.
   - **Rollout HTTP `400` Split (`LLMContextOverflowError` Recovery vs `LLMInfrastructureError`):** If a rollout turn hits HTTP `400` because the prompt exceeded the model's context/input token limit, `llm_client.py` raises `LLMContextOverflowError` immediately (0 transport retries, 0 key rotation) so `Terminus2AgentLoop` runs upstream Harbor's recovery ladder (unwind recent pairs to `4000` free tokens $\rightarrow$ 3-step QA summary $\rightarrow$ short summary + last `1000` screen chars $\rightarrow$ instruction + last `1000` screen chars), scoring the trial as failed (`reward = 0.0, infra_error = False, hit_token_cap = True`) only if all fallbacks fail. Any other rollout HTTP `400` (malformed API schema/parameter) raises `LLMInfrastructureError` (`infra_error = True`) without crashing the multi-hour `rrsi-run` process.
   - **`MAX_TOKENS` Billed-Token Accounting:** When a turn hits `finishReason == "MAX_TOKENS"`, `llm_client.py` extracts `usageMetadata` *before* raising `LLMResponseValidationError` (capped at `max_retries` validation retries regardless of key-pool size) and `agent_loop.py` adds those billed tokens into `policy_tokens` / `subagent_tokens` so truncated verbose outputs cannot evade $\Delta C$.

6. **Blind Held-Out Evaluation (`--mode test`):**
   - Evaluates `rounds/round_00_H0/editable` vs `champion_editable/` on unseen `local_bench_rsi/test/` using `selection_seeds` from `latest_state.json` (or explicit `--seeds 4` recommended for tighter intervals), reporting per-task win/tie/loss tables, relative total-token $\Delta C$, and 95% paired task-level bootstrap confidence intervals (`10,000` resamples).
