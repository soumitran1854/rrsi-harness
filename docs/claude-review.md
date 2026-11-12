# Review: RRSI implementation on Terminus-2 (pre-training-run check)

Reviewer: Claude (Opus 5.5) · Date: 2026-11-06 · Scope: `src/rrsi_exp/`, `harnesses/terminus2_base/`, `local_bench_rsi/`, `scripts/import_tb2_subset.py`, the three live runs in `experiments/live*`, checked against `papers/rrsi.pdf` (arXiv:2609.24972v3, main text plus Appendix D and E). `config/api_keys.txt` was not opened.

## Verdict

Don't start the full training run yet.

The overall design is sound. The harness/engine split, the contract, the sandbox and the Algorithm 2 gate logic are mostly faithful to the paper, and the 17 unit tests pass. But four problems would make a 10-round run either uninterpretable or a waste of budget:

1. The paper's hyperparameters are used unscaled on a benchmark 9× smaller.
2. The calibrated noise band is lost on every resume.
3. The trial cache can silently reuse results from a different harness.
4. The default policy model is probably too weak to produce any signal.

Each of these is a small code change. The fixes are listed in [Pre-run checklist](#pre-run-checklist).

---

## P0: fix before the run

### P0-1. δ and β1 are copied from the paper but are defined per pass, so they don't carry over to 10 tasks × k=2

The paper states its thresholds in units of passes (Appendix E.1):

- δ = 0.017 means 3 passes out of 89 × 2 = 178 trials.
- β1 = 44.5 means 25% extra tokens allowed per additional pass (0.25 × 178).

Here the evolve set is 10 tasks × 2 seeds = 20 trials, so one pass is worth 0.05.

| Quantity | Paper (178 trials) | Code now (20 trials) | Effect here |
| --- | --- | --- | --- |
| δ = 0.017 | 3 passes | 0.34 of a pass | Any single lucky pass clears the noise band |
| β1 = 44.5 | +25% tokens per pass | +222% tokens per pass | The cost regularizer (Eq. 7) is effectively off |

The pilot calibration ([rrsi_optimizer.py:264-312](../src/rrsi_exp/rrsi_optimizer.py#L264-L312)) helps only partly. It uses the mean absolute half-split difference, which is a central value, not a tail. I simulated 10 tasks × k=2 with a typical TB2 pass-rate profile; the real numbers must come from your own pilot:

- The calibrated δ comes out at about 0.13. An unchanged harness still shows ΔS > δ in about 14% of evaluations.
- With δ = 0.017, which is what you get after a resume (see P0-2), that rises to about 41%.
- Over 10 rounds × 2 candidates, at least one noise-driven acceptance is close to certain (about 95%).
- The 95th percentile of the null ΔS is about 0.20, which is 4 passes.

**Fix:**

- Set δ to a tail quantile of the null, for example the 95th percentile of ΔS between two independent k-seed H0 evaluations. A 2k-seed pilot gives you exactly that.
- Set β1 = 0.25 × (|D_evolve| × k) = 5.0.
- Keep β0 = 0.10.
- Add `--noise-band-delta`, `--beta1` and similar CLI flags, so these values are explicit and recorded in the run manifest.

**Implication you should decide on consciously:** at 20 trials, δ ≈ 3–4 passes means only large gains will be accepted. If that is too conservative, the remedy is more evolve trials (k=3–4, or 20–30 train tasks), not a smaller δ. The paper calls δ "the one value that must not be tuned".

### P0-2. The calibrated δ is not saved in the checkpoint, so resuming reverts to 0.017

- Calibration runs only on a fresh start ([rrsi_optimizer.py:1227-1229](../src/rrsi_exp/rrsi_optimizer.py#L1227-L1229)).
- `save_checkpoint` doesn't persist `noise_band_delta` ([rrsi_optimizer.py:1049-1068](../src/rrsi_exp/rrsi_optimizer.py#L1049-L1068)).
- The resume path builds a fresh `RRSIRegularizationConfig` with the default 0.017 ([cli.py:271](../src/rrsi_exp/cli.py#L271)).

The README's recommended flow, `--rounds-to-run 1` and then re-running, therefore runs round 1 with the calibrated δ and rounds 2+ with 0.017, which is the 41% false-accept regime.

Separately, `--mode pilot` writes `pilot_calibration.json`, but nothing reads it ([cli.py:381-390](../src/rrsi_exp/cli.py#L381-L390)), so the pilot result can't be fed into training.

**Fix:**

- Persist the δ/β values, and the H0 pilot statistics, in the checkpoint, and restore them on resume.
- Have `train` read `pilot_calibration.json` when it exists.
- Fail loudly if neither a checkpoint value nor a pilot value is available.

### P0-3. The trial cache is keyed only by version name, so stale results get reused

`evaluate_cohort` reuses `runs/<split>_<version>/<task>_s<seed>/trajectory.json` whenever the version string, task and seed match ([rrsi_optimizer.py:680-698](../src/rrsi_exp/rrsi_optimizer.py#L680-L698)). Version names (`H0`, `H1`, …) restart in every run, and `--fresh` deletes `rounds/` and `checkpoints/` but not `runs/` or `editable_states/` ([rrsi_optimizer.py:1159-1165](../src/rrsi_exp/rrsi_optimizer.py#L1159-L1165)). Two concrete consequences:

- Re-running with `--fresh` into the same `--output-dir`: the new `H1` is scored with the old `H1`'s trajectories, even though its editable files differ.
- Changing `--flash-model`, `--max-turns`, or the harness code, then reusing the output directory: H0 is not re-run.

**Fix:**

- Include a content hash in the cache check: a hash of the editable files, the harness package files, the policy model name, max_turns and the token cap. Store it in `TrajectoryRecord.editable_state_meta` and compare it on load.
- Make `--fresh` also wipe `runs/` and `editable_states/`.

### P0-4. The default policy is `gemini-2.5-flash-lite`, which risks a floor effect

The code defaults to `gemini-2.5-flash-lite` with thinking disabled ([llm_client.py:402](../src/rrsi_exp/llm_client.py#L402), [llm_client.py:420](../src/rrsi_exp/llm_client.py#L420)). `docs/paper-explanation-overview.md` says the policy is `gemini-3.8-flash`.

For reference, in the paper (Table 4) Gemini 3.1 Flash Lite scores 11.2% on the whole of TB2.1. In your live runs, 2.5-flash-lite failed cobol-modernization, which is tagged "easy", after 16 turns.

If H0 passes only 0–2 of 20 trials:

- ΔS is dominated by noise.
- The proposer gets no contrastive signal.
- Evolution will mostly learn stopping behaviour, not mechanisms.

The paper's coding result used Gemini 3.5 Flash (64.6 → 78.7).

**Fix:**

- Decide on the policy explicitly and pass `--flash-model` on every command, not just the default.
- Run `--mode pilot` first and only proceed if H0 lands roughly in the 20–60% range on the train split, with at least 3–4 tasks that are sometimes-pass, sometimes-fail. Those tasks are where harness edits can show up.
- Tasks that every arm always fails (or always passes) add cost but no signal.

---

## P1: fix before the run if possible; they hurt search quality

### P1-1. The proposer only ever sees the alphabetically first failing tasks

Records are sorted by `(task_id, seed)` ([rrsi_optimizer.py:777-778](../src/rrsi_exp/rrsi_optimizer.py#L777-L778)), and the prompt includes `failure_summaries[:8]` ([rrsi_optimizer.py:874](../src/rrsi_exp/rrsi_optimizer.py#L874)). With most of H0 failing, that is always build-cython-ext, cobol-modernization, count-dataset-tokens and git-multibranch (2 seeds each). regex-log, sqlite-db-truncate, torch-tensor-parallelism and tune-mjcf never reach the proposer.

**Fix:** show one failure per task (round-robin across tasks), with the seed rotated across rounds.

### P1-2. Feedback F_t is too thin to diagnose harness problems

Each failure contributes only:

- the last 800 characters of the verifier log, and
- the last 400 characters of the final terminal screen ([rrsi_optimizer.py:795-807](../src/rrsi_exp/rrsi_optimizer.py#L795-L807)).

The proposer never sees what the agent did: its commands, analysis or plan, turn count, whether it hit the turn cap, completion-gate firings, or parse warnings. The paper has an explicit analyst step ("F_t ← Analyze(H_t, D_evolve)"; the analyst writes the cross-round failure feedback, §4.1). That step doesn't exist here. Harness-level fixes, such as verification before completion or polling long jobs (the paper's accepted R0-A edit), are only discoverable from trajectories, not from pytest tails.

**Fix:** add an `analyze` call, for example on the pro tier. Per failed trial, it reads a compressed trajectory (each turn's plan, commands and an observation snippet, plus the verifier summary) and emits a short behavioural diagnosis. The proposer then gets those diagnoses. Also include one or two passing trajectories for contrast.

### P1-3. Candidates that fail before measurement pollute the edit history

Three kinds of candidate never get a measurement:

- the proposer errored,
- the candidate failed the integrity check, or
- the leakage critic rejected it.

All three are still appended to L_t with ΔS = 0.0. When no component changed, they fall back to `default_comp` ("prompt") ([rrsi_optimizer.py:1586-1603](../src/rrsi_exp/rrsi_optimizer.py#L1586-L1603)).

The paper (Eq. 10) says "ignoring candidates that fail before a valid measurement is obtained". Here these records:

- mark components as tried, which shrinks U_t;
- feed g_t(ℓ) = 0, which pushes components into the pruning set B_t that they never earned;
- can make "prompt" look tried and unproductive after two proposer timeouts.

**Fix:** record these candidates in the audit log only, or keep them in L_t with a `measured=False` flag that the σ/U_t/g_t/B_t computations skip. They can still be shown to the proposer as text.

### P1-4. B_t handling works against the paper's pruning rule

The paper says the proposer receives B_t "together with any previously accepted edits associated with those components and is instructed to remove unproductive machinery" (D.2). The code does something different. `prune_candidate_pre_rollout` reverts the candidate's edits to any B_t component whenever more than one locus changed ([rrsi_optimizer.py:988-997](../src/rrsi_exp/rrsi_optimizer.py#L988-L997)). If the proposer follows the directive and simplifies a B_t component alongside another edit, the simplification is undone. In effect B_t blocks deletions instead of encouraging them.

**Fix:**

- Remove the automatic reversion.
- Pass the accepted edits for each B_t component (diff and round) into the proposer prompt.
- Optionally reserve a slot for a pure deletion candidate.

### P1-5. No-op candidates are evaluated at full cost and can be accepted

Nothing checks that a candidate actually differs from its parent after `apply_edits` and pruning ([rrsi_optimizer.py:1467-1485](../src/rrsi_exp/rrsi_optimizer.py#L1467-L1485)). A proposal with `edited_loci` but no matching `updates` (or one whose updates were filtered out) costs 20 trials. Given P0-1, it then has a real chance of being promoted as a "new" version of an identical harness.

**Fix:** if `detect_changed_loci(...)` is empty, log `rejected_noop` and skip evaluation.

### P1-6. The deterministic leakage scan has false positives and reads the test split

The scanner rejects a candidate if any `leak_token` appears as a substring anywhere in the editable files ([rrsi_optimizer.py:507-524](../src/rrsi_exp/rrsi_optimizer.py#L507-L524)). Several tokens are generic words:

- `sqlite` (from sqlite-with-gcov)
- `model.pt`, `secret.txt`, `answer.txt`, `summary.csv`, `main.tex`, `program.py`

A perfectly generic skill such as "inspect SQLite databases with sqlite3" would be rejected outright.

The token list is also built from `all_known_tasks`, which includes the test split. Selection therefore depends, weakly, on held-out content.

**Fixes:**

- Drop generic tokens: anything that is a common English or tool word, or shorter than about 8 characters without a path separator.
- Match on word boundaries.
- Use evolve-split tokens only for selection.
- Keep a separate post-hoc scan of the final champion against test tokens as a reporting check.

---

## P2: fidelity and robustness (document or fix when convenient)

- **The cost metric ignores summarization tokens.** ΔC uses `policy_tokens`, which excludes the 3-step summarizer calls ([agent_loop.py:394](../harnesses/terminus2_base/agent_loop.py#L394)). Those calls run on the same policy model. A context-management edit that summarizes more often looks free. Tokens burned on `MAX_TOKENS` retries are also never counted. Use `total_tokens` for ΔC.
- **The cosine budget schedule differs from Eq. 4.** The paper uses ⌈·⌉ with t/T for t = 0…T−1. The code uses floor and t/(T−1) ([rrsi_optimizer.py:187-202](../src/rrsi_exp/rrsi_optimizer.py#L187-L202)). For T=10 the code gives [4,3,3,3,2,2,1,1,1,1] and the paper gives [4,4,4,4,3,3,3,2,2,2]. The paper is itself inconsistent here: its formula never reaches b_min = 1, but its text says the closing rounds carry a single edit. Either choice is defensible; state which one you use in the write-up.
- **The edit budget counts loci, not atomic edits.** With only 5 loci, b_t = 4 is nearly unconstrained. At b_t = 1 the proposer can still rewrite the entire system prompt (many atomic changes in one locus). If you want the L0 analogy to mean something, ask the proposer for an `edits: [{locus, hypothesis, change}]` list, count those, and log one L_t record per atomic edit with its own hypothesis (D.2).
- **The LLM simplicity pruner is not part of RRSI.** The pruner rewrites `completion_gate` after the leakage critic has screened it ([rrsi_optimizer.py:999-1038](../src/rrsi_exp/rrsi_optimizer.py#L999-L1038), [harness.py:293](../harnesses/terminus2_base/harness.py#L293)). In the paper, the "pruner" is the cost rule plus structural pruning, not a text rewriter. The rewritten text is never re-screened, and the measured candidate is no longer the one the proposer hypothesised. Set `enable_llm_simplicity_pruner=False` for a paper-faithful run.
- **The critic gets the wrong inputs.** It receives the whole serialized state but neither the diff nor any description of the evolve tasks ([rrsi_optimizer.py:945-955](../src/rrsi_exp/rrsi_optimizer.py#L945-L955)). The paper's critic reads the diff and also checks that the declared component matches the diff. Send it the diff, the list of evolve task IDs, and one-line task summaries.
- **The proposer sees only part of the history.** It gets the last 12 L_t records ([rrsi_optimizer.py:810](../src/rrsi_exp/rrsi_optimizer.py#L810)), about 3–4 rounds. The paper conditions on the full history. Summarize older rounds per component instead of truncating.
- **The agent's time limit is not enforced.** `task.timeout_sec` (900 s for TB2) is recorded but never applied ([sandbox.py:581](../src/rrsi_exp/sandbox.py#L581)). Trials are bounded only by `max_turns=30` and a 60 s per-command cap. A single turn with many 60 s commands has no wall-clock limit. Enforce the task timeout around `harness.solve`.
- **Several behaviours differ from upstream Terminus-2.** Keep them identical across arms (they are), but list them as deviations in the write-up:
  - A summarization trigger fires every 22 turns ([agent_loop.py:133](../harnesses/terminus2_base/agent_loop.py#L133)). Upstream triggers only on context pressure. It does make the context_mgmt locus non-inert at 30 turns, which is a reasonable design choice, but it should be stated.
  - The turn cap is 30 (upstream has no turn cap; it is bounded by the task timeout).
  - The shell is started as `bash --norc --noprofile` ([tmux_session.py:96](../harnesses/terminus2_base/tmux_session.py#L96)). Check this against upstream Harbor's start command. If upstream uses a login shell, task images that set PATH in profile files will behave differently.
- **HTTP 400 aborts the whole run.** 400 is classed as a fatal configuration error ([llm_client.py:55](../src/rrsi_exp/llm_client.py#L55), [llm_client.py:886-891](../src/rrsi_exp/llm_client.py#L886-L891)). A per-request 400, such as a prompt over the input limit caused by a context-bloating candidate, kills a multi-day run instead of becoming an infra error or a failed trial. Treat a 400 on a rollout call as a failure of that trial only, unless the same 400 also happens on the smoke test.
- **`--mode test` rebuilds H0 from the harness default directory** ([cli.py:399](../src/rrsi_exp/cli.py#L399)), not from the run's archived `base_editable/`. If training started from `--editable-state-dir`, the test compares against the wrong baseline. Load `archive[0]` from the checkpoint.
- **The automatic final test uses 1 seed.** The final test inside `evolve` hard-codes `seeds=(0,)` ([rrsi_optimizer.py:1652](../src/rrsi_exp/rrsi_optimizer.py#L1652)). Prefer the explicit `--mode test --seeds N` path, and see the statistical note below.

---

## Checked and correct

These match the paper or upstream code, or are sound engineering:

- **Algorithm 2 gate** ([rrsi_optimizer.py:315-504](../src/rrsi_exp/rrsi_optimizer.py#L315-L504)):
  - stability floor Ŝ′ ≥ S★ − δ (Eq. 5);
  - Eq. 7 cost branch when ΔS > δ;
  - Eq. 17 within-band branch with w_s = 0 for coding;
  - structural novelty ν over {client_tool, skill, memory, subagent} with N_t(ℓ) = 0 (Eq. 15–16);
  - argmax over admissible candidates, or keep the incumbent;
  - S★ ← max(S★, Ŝ_{t+1}).
- **Infra-error handling:** pairs with an infra error on either side are excluded from both arms, and the gate aborts above 20% infra rate. This fixes the earlier "infra error scored as 0" issue.
- **Exploration and pruning formulas:** the stall indicator σ_t (Eq. 13), the untried set U_t, and g_t/B_t (Eq. 11, 14) are correct, apart from the history pollution in P1-3. m = 2 candidates with m_draft = 1 exploratory slot matches Table 5.
- **Screening order:** the leakage critic runs before any rollout and fails closed on errors. The paper notes that screening before evaluation is the important property.
- **Test isolation:**
  - tests are copied into the container only after `solve()` returns;
  - every trial gets a fresh container with no host mounts;
  - the TB2 `reward.txt` convention is honoured, and `passed` requires reward ≥ 0.999 plus exit code 0.
- **Terminus-2 port:**
  - JSON parser with auto-fixes and warnings;
  - double-confirm completion gate;
  - 10 KB head/tail output limit;
  - tmux >16 KB paste-buffer path;
  - incremental-output diffing (this fixes an `idx` bug present upstream).
  In the cobol trajectory, the stale-looking observations at turns 13–14 are correct: they are the output of the `cat data/*.DAT` commands the model put at the end of those batches.
- **Key failover and state handling:** sticky API keys per task with failover mid-task are correct for a stateless provider. Editable states are snapshotted per round.
- **The TB2 importer never copies `solution/`.** The train/test split is seeded and recorded in `subset_manifest.json`.
- **Tests:** `python -m unittest discover -s tests` passes 17 of 17.

---

## Statistical note for the presentation

Even after the fixes, 10 test tasks × k=2 is a small held-out set:

- One task flipping from fail to pass is +10 points.
- The paired task-level bootstrap CI (Appendix E.2, which the code implements correctly) will typically span ±10–15 points.

Plan the claim accordingly:

- Report the per-task win/tie/loss table, the bootstrap CI, and token cost (ΔC). Don't report the point estimate alone.
- Run the test split with k ≥ 4, which is cheap compared with training.
- If budget allows, report the evolve-split gain and the held-out gain side by side. The paper's main argument is the gap between them: RRSI accepts less on the evolve split and keeps more on held-out tasks.
- Optionally add an unregularized arm: plain argmax, no budget, no critic. On the same tasks, this is the cleanest way to show what the regularizers are buying.

## Pre-run checklist

1. Fix P0-3 (cache hash and a `--fresh` that really wipes), then use a brand-new `--output-dir`.
2. Pick the policy model and pass `--flash-model` on every command.
3. Run `--mode pilot --seeds 2`, which gives 4 H0 seeds on train. Check the H0 pass rate and how many tasks are sometimes-pass, sometimes-fail (P0-4).
4. From the pilot, set δ to the 95th percentile of the null ΔS between two 2-seed halves, set β1 = 5.0, and persist both in the checkpoint (P0-1, P0-2).
5. Apply P1-1 to P1-6. P1-2 (the analyst) is the largest change, but it is the one most likely to make the proposer useful.
6. Disable the LLM simplicity pruner. Switch ΔC to total tokens.
7. Smoke-test 1 round with `--rounds-to-run 1`. Then confirm the following before continuing:
   - the round report shows the intended δ/β1;
   - the proposer prompt (in `llm_calls.jsonl`) contains failures from every train task;
   - no candidate was evaluated with an empty diff.

**Rough cost at the current settings:** each round is 2 candidates × 10 tasks × 2 seeds = 40 trials. Your cobol trial used about 170k policy tokens over 16 turns. Ten rounds plus pilot and H0 is about 460 trials. That is on the order of 60–80M policy tokens and a day or more of sequential wall-clock time. This is another reason to get steps 1–7 right before launching.

---

## Post-Review Implementation & Multi-Round Verification Log (Rounds 1–4)

> **Purpose of this section:** Preserve a complete, auditable engineering record of every issue flagged by **Claude Opus 5.5** across all four review iterations (`Round 1` initial review above $\rightarrow$ `Round 2` specification alignment $\rightarrow$ `Round 3` pre-run verification $\rightarrow$ `Round 4` cross-thread watchdog catch) and how each item was resolved and unit-tested in `rrsi_exp` (**17/17 $\rightarrow$ 24/24 tests passing**).

---

### Round 1 — Resolution Matrix for Initial Review (`P0`, `P1`, and `P2` Items)

#### `P0` Blockers (All Resolved)

| ID | Issue Flagged in Round 1 | Final Design & Code Resolution | Key Files Modified |
| :--- | :--- | :--- | :--- |
| **P0-1** | Hardcoded paper-scale `delta = 0.017` (< 1 pass on 20 trials) and missing `delta`/`beta` persistence on checkpoint resume; live `--mode train` defaulted to uncalibrated `delta` | Live `--mode train` now requires calibrated `delta` (`require_calibrated_delta=True`) from `<output_dir>/pilot_calibration.json` (or `--pilot-calibration-file` / explicit `--noise-band-delta`). `delta`, `beta_0`, `beta_1`, `delta_source`, and `delta_null_quantile` are persisted in `checkpoints/latest_state.json`, per-round `round_report.md`, and `run_manifest.json`, and restored faithfully across `--rounds-to-run 1` resumes unless explicitly overridden on the CLI. | `src/rrsi_exp/rrsi_optimizer.py`, `src/rrsi_exp/cli.py` |
| **P0-2** | Paper-scale `beta_1 = 44.5` (derived for 178 trials) gave +232% token allowance per single trial flip on 20 trials | Auto-scaled `beta_1 = 0.25 * N_trials` (`N_trials = len(train_tasks) * len(selection_seeds)`), preserving exact paper semantics (+25% relative total-token allowance per +1 net trial pass: `5.0` at 20 trials, `44.5` at 178 trials), with optional `--beta1` CLI override. | `src/rrsi_exp/rrsi_optimizer.py`, `src/rrsi_exp/cli.py` |
| **P0-3** | Trial cache paths depended only on `(phase_label, harness_id, task_id, seed)` without hashing `editable_dir` or code, and `--fresh` only deleted `checkpoints/latest_state.json` | Added `compute_editable_state_hash(editable_dir)` + `compute_package_code_hash(...)` -> 16-hex `cache_fingerprint` embedded in `trajectory.json` and `trial_result.json`; cache hits require an exact `cache_fingerprint` match. `--fresh` now wipes stale `runs/`, `rounds/`, `checkpoints/`, `champion_editable/`, `audit_log.jsonl`, `llm_calls.jsonl`, and `analyst_cache.json` (preserving `pilot_calibration.json` so `--mode pilot` followed by `--mode train --fresh` works cleanly). | `src/rrsi_exp/contracts.py`, `src/rrsi_exp/sandbox.py`, `src/rrsi_exp/rrsi_optimizer.py`, `src/rrsi_exp/cli.py` |
| **P0-4** | Unverified default model IDs & policy baseline difficulty floor/ceiling | Added pre-flight live API smoke check (`verify_tier_connectivity()` — 1 tiny call per active tier before Docker trials) and upgraded `--mode pilot` to run `2k` (`>= 4`) seeds of `H0` on `train`, computing `H0` pass rate, mixed-variance task count (`0 < pass_rate < 1`), and flagging a warning unless `H0` is in `20–60%` with `>= 3` mixed-variance tasks. | `src/rrsi_exp/llm_client.py`, `src/rrsi_exp/rrsi_optimizer.py`, `src/rrsi_exp/cli.py` |

#### `P1` Methodology & Signal-Quality Issues (All Resolved)

| ID | Issue Flagged in Round 1 | Final Design & Code Resolution | Key Files Modified |
| :--- | :--- | :--- | :--- |
| **P1-1** | `failed[:12]` took failures in alphabetical task order (only first ~6 tasks visible to Proposer) | Replaced with task-stratified **round-robin** sampling across task IDs (`_select_round_robin_failures`), guaranteeing every failing task contributes at least one failure record before any task contributes a second, and increased default cap to `max_failure_snippets = 20`. | `src/rrsi_exp/rrsi_optimizer.py` |
| **P1-2** | Missing Trajectory Analyst (`F_t`): Proposer only saw `verifier_failure[:1200]` and `agent_final_message[:600]` | Added batched `pro`-tier **Trajectory Analyst** (`_run_trajectory_analyst`) reading structured turn-by-turn digests across all train trials (`passed` + `failed`), producing per-task root-cause failure modes + cross-task systemic patterns (`F_t`), cached in `analyst_cache.json` while the incumbent harness is unchanged, with safe raw-snippet fallback if the Analyst call fails (`--disable-analyst` available for ablations). | `src/rrsi_exp/rrsi_optimizer.py`, `src/rrsi_exp/cli.py` |
| **P1-3** | Pre-rollout rejected candidates were appended to `L_t` (`edit_history`) with `delta_S = 0.0`, polluting `T_t`, `U_t`, `g_t(l)`, and `B_t` | `L_t` (`edit_history`) now records **only rollout-evaluated candidates with valid gate evaluations**. Pre-rollout rejections (leakage critic, no-op diff, integrity validation) are stored separately in `pre_rollout_warnings` (`[-6:]`) so the Proposer avoids repeating leakage mistakes without corrupting `T_t`, `U_t`, `g_t(l)`, or `B_t`. | `src/rrsi_exp/rrsi_optimizer.py` |
| **P1-4** | Simplicity Pruner (`pro`) ran unconditionally before rollouts and could rewrite `argon` proposals into empty no-op diffs that still consumed 20 Docker trials | Disabled Simplicity Pruner by default (`enable_simplicity_pruner: bool = False`, opt-in via `--enable-simplicity-pruner`) and added a mandatory **pre-rollout No-Op Guard**: if `actually_changed_loci` is empty or `diff_vs_parent.patch` is blank, the candidate is immediately rejected pre-rollout (`rejected_noop`) with zero Docker trials spent. | `src/rrsi_exp/rrsi_optimizer.py`, `src/rrsi_exp/cli.py` |
| **P1-5** | Deterministic leakage scanner checked `D_test` task IDs/tokens during training and used raw substring `in` matching | Split leakage sets cleanly: during `--mode train`, the leakage scanner checks **only `D_evolve` (`train_tasks`)** and never touches `test_tasks`; upgraded token matching from raw substring `in` to case-insensitive identifier/word-boundary regex `(?<![a-z0-9_])token(?![a-z0-9_])` to eliminate substring false positives. | `src/rrsi_exp/rrsi_optimizer.py` |
| **P1-6** | `TmuxSession.start()` used `bash --norc --noprofile` inside Docker containers, skipping `/etc/profile` tool `PATH` entries (`conda`, `uv`, `cargo`, `nvm`) | Verified upstream Harbor (`harbor/agents/terminus_2/tmux_session.py:402` uses `'bash --login'`). Added `SandboxEnvironment.is_docker`: `TmuxSession.start()` now runs `'bash --login'` inside `DockerSandbox` and `'bash --norc --noprofile'` inside `HostSubprocessSandbox` (keeping local host tests hermetic). | `src/rrsi_exp/contracts.py`, `src/rrsi_exp/sandbox.py`, `harnesses/terminus2_base/tmux_session.py` |

#### `P2` Robustness & Fidelity Fixes (All 11 Resolved)

1. **`Delta C` over `total_tokens` (`rrsi_optimizer.py`):** Switched `EvaluationSummary.mean_tokens` (and `Delta C` in Eq. 6–7 & Eq. 17) from `policy_tokens` alone to `total_tokens` (`policy_tokens + subagent_tokens`) so 3-step QA context compaction overhead is priced into the Ridge cost gate.
2. **`B_t` Proposer context (`rrsi_optimizer.py`):** Passed structured per-component recent maximum gains `g_t(l)` and previously accepted diffs on unproductive components `B_t` instead of telling the Proposer to revert arbitrary lines of `H0`.
3. **`--mode test` seed & `H0` consistency (`cli.py`, `rrsi_optimizer.py`):** Evaluated against the archived `rounds/round_00_H0/editable` snapshot using `selection_seeds` from `latest_state.json` unless `--seeds` is explicitly passed (e.g., `--seeds 4` for tighter test CIs).
4. **Hard trial wall-clock deadline (`contracts.py`, `agent_loop.py`, `sandbox.py`):** Passed `timeout_sec` into `harness.solve(...)`, clamped per-command `tmux` waits to remaining task budget, and added a hard container `threading.Timer` watchdog (`task.timeout_sec + 30s` grace) in `sandbox.py` so hung loops cannot block indefinitely.
5. **Per-trial rollout HTTP `400` isolation (`contracts.py`, `llm_client.py`, `sandbox.py`):** Stopped rollout HTTP `400` responses from crashing the entire multi-hour `rrsi-run` process (further refined in Round 3 below into context-overflow failed trial vs malformed-request `infra_error`).
6. **`MAX_TOKENS` token accounting (`contracts.py`, `llm_client.py`, `agent_loop.py`):** Extracted `usageMetadata` *before* checking `finishReason == "MAX_TOKENS"`, accumulated tokens across capped validation retries (`validation_failures <= max_retries`), attached them to `LLMResponseValidationError`, and recorded them into trial `policy_tokens` / `subagent_tokens`.
7. **Live UI turn streaming (`agent_loop.py`):** Wrote `live_status.json` + incremental `trajectory.json` at Turn 0 (`running`) as well as after every turn so `rrsi-ui` displays Turn 1 while the first LLM call is still in flight.
8. **Cosine edit budget documentation (`ARCHITECTURE_AND_5_VS_9_LOCI.md`):** Documented `floor` discretization (`[4, 3, 3, 3, 2, 2, 1, 1, 1, 1]` for `T = 10`).
9. **Compaction trigger documentation (`ARCHITECTURE_AND_5_VS_9_LOCI.md`):** Documented dual trigger (`free_tokens < 8000` or `turn_idx == 23` out of `max_turns = 30`).
10. **Older `L_t` history compression (`rrsi_optimizer.py`):** Kept the 12 most recent records verbatim plus a per-component summary (`older_history_by_component`: eval count, accepted count, best/last `Delta S`, mean `Delta C`, last outcome) for all older records instead of dropping `edit_history[:-12]`.
11. **Expanded automated test suite (`tests/`):** Added dedicated unit tests covering cache-fingerprint invalidation, checkpoint `delta`/`beta_1` persistence, pre-rollout no-op rejection, round-robin failure selection, and within-band `Delta S >= 0`.

---

### Round 2 — Specification Alignment Refinements (Claude Feedback #2)

Before writing code, we aligned with Claude on exact statistical choices and incorporated five tightened rules:

1. **90th-Percentile `2k`-Seed Pilot Null with Hard Floor `2 / N_trials`:**
   - Instead of using a 1-vs-1 split of a 2-seed training run (which measures single-seed variance $\sqrt{2}$ too wide) or an overly conservative 95th percentile on small cohorts, `--mode pilot --seeds k` runs **`2k` seeds** (`max(4, 2*k)`) of baseline `H0` on `D_evolve`, enumerates disjoint `k`-vs-`k` seed splits, takes the **90th percentile** of the one-sided null $\Delta S = S_B - S_A$, and applies a hard floor of **`2 / N_trials`** (`0.10` on `10 tasks x 2 seeds = 20` trials).
2. **Within-Noise-Band Non-Degradation Rule (`Delta S >= 0` in Eq. 17):**
   - With small-cohort $\delta \ge 0.10$ and coding weight $w_s = 0$, pure Eq. 17 ($-w_c \Delta C + w_n \nu_t > 0$) would admit a cheaper candidate ($\Delta C < 0$) even when it scored **2 passes worse** ($\Delta S = -0.10$, satisfying $\hat{S}(H') \ge S^\star - \delta$ whenever $S^\star = \hat{S}(H_t)$). Requiring **`Delta S >= 0`** inside the within-band branch ensures token-saving or structurally novel ties are accepted only when evolve pass rate does not degrade.
3. **4-Seed Pilot Readiness Gate (`20–60%` + Mixed-Variance Tasks):**
   - Kept current default model IDs (`gemini-2.5-flash-lite` / `gemini-3.1-pro-preview` / `gemini-4-argon`), guarded by pre-flight connectivity smoke checks and the 4-seed pilot diagnostic (`20–60%` `H0` pass rate + `>= 3` tasks with `0 < pass_rate < 1`). *(Post-pilot update: after the live 40-trial pilot flagged `0/40` floor effect on `gemini-2.5-flash-lite`, default `flash_model` was upgraded to `gemini-3.1-flash-lite`.)*
4. **Incumbent-Keyed Trajectory Analyst Cache (`analyst_cache.json`):**
   - Keyed the `pro`-tier Analyst output `F_t` by `(incumbent_editable_hash, train_trial_set_signature)` so rejected rounds where `H_{t+1} == H_t` reuse `F_t` at **zero extra `pro` API calls**.
5. **Per-Component Older Ledger Summarization:**
   - Summarized records older than the last 12 per component rather than truncating early-round evidence.

---

### Round 3 — Pre-Run Verification Refinements (Claude Feedback #3, 6 Catches)

After verifying `22/22` passing tests on the Round 2 implementation, Claude flagged 6 final pre-launch refinements—all implemented and verified:

1. **Validate Pilot `eval_seeds_k == len(selection_seeds)` on `--mode train`:**
   - Because evaluation noise scales as $1/\sqrt{k}$, calibrating $\delta$ on `k = 2` (`--mode pilot --seeds 2`) and later running `--mode train --seeds 3` (or `--seeds 1`) would apply a mis-scaled noise band. `RRSIOptimizer.evolve()` now validates `pilot_data["eval_seeds_k"] == len(self.config.selection_seeds)` whenever `pilot_calibration.json` is loaded and refuses to start with a clear `ValueError` on mismatch unless `--noise-band-delta` is explicitly passed.
2. **Richer Analyst Per-Trial Digest (`first 2 + last 6` turns):**
   - Upgraded `_compact_trial_digest_for_analyst()` from sending only the last 4 command strings (`80` chars, no terminal output) to sending **`first 2 + last 6` turns** (with `{"omitted_turns": N}` in between when `len(turns) > 8`), each with `plan` (`150` chars), up to `3` commands (`120` chars each), flags (`parse_error`, `pending_completion_gate`, `summarization_triggered`), and a `200`-char head+tail `terminal_snippet`.
3. **Exclude API Rate-Limit / Retry Backoff Waits from Task Deadlines (+ `>20%` Infra Classification):**
   - Previously, `429`/`5xx` exponential backoff sleeps counted against `task.timeout_sec`, turning transient API throttling into fake harness timeouts (`reward = 0.0, infra_error = False`).
   - Now `GeminiTieredRouter` accumulates retry/cooldown sleep seconds per trial; `Terminus2AgentLoop._effective_deadline()` and `sandbox.py`'s watchdog dynamically extend the task deadline by accumulated backoff (capped at `+max(120s, task.timeout_sec)`), and if a trial still hits a wall-clock timeout after spending **`> 20%` of `task.timeout_sec`** waiting on API backoff, `sandbox.py` marks `infra_error = True` so the gate excludes the noisy pair instead of penalizing the candidate.
   - *(Bonus bug caught by our unit test during this fix)*: Fixed `SequentialReserveKeyPool.acquire_active_slot()` so single-key pools (or multi-key pools where every enabled key has failed once and cooled down) clear `exclude_slot_ids` once cooldown expires instead of spinning until deadline.
4. **Distinguish Context-Limit Rollout HTTP `400` (`LLMContextOverflowError`) from Infra `400`s:**
   - Added `LLMContextOverflowError` and `_is_prompt_context_limit_400()` in `llm_client.py`: when a rollout prompt exceeds the model's input/context token limit (a genuine harness context-management failure, e.g., broken summarizer or bloated prompt/interceptor), `llm_client.py` raises `LLMContextOverflowError` **immediately without retrying or rotating API keys**, and `agent_loop.py` / `sandbox.py` record a normal failed trial (`reward = 0.0, passed = False, infra_error = False, hit_token_cap = True`). All other rollout HTTP `400`s (malformed API request / bad model parameter) remain `LLMInfrastructureError` (`infra_error = True`).
5. **Exclude Infra-Aborted Candidates from `L_t` (`edit_history`):**
   - Previously, `if gate_eval.num_valid_pairs > 0:` still appended `L_t` records when a candidate aborted on `> 20%` infra errors (`outcome_category == "rejected_infra_error"`, e.g. `15/20` valid pairs and `5/20` infra errors). Now `edit_history` excludes `("rejected_infra_error", "rejected_infra_abort")` completely so noisy partial scores never corrupt `T_t`, `U_t`, `g_t(l)`, or `B_t` (logging an operational note in `pre_rollout_warnings` instead).
6. **Document Independent `pilot_h0` vs. Training `H0` Runs:**
   - Clarified in `ARCHITECTURE_AND_5_VS_9_LOCI.md` and CLI output that `--mode pilot` writes under `runs/pilot_h0__H0__*` while `--mode train` evaluates baseline `H0` **independently** under `runs/train__H0__*`, keeping training `S(H0)` statistically unconditioned on the pilot realization used to calibrate $\delta$.

---

### Round 4 — Final Concurrency Catch: Cross-Thread Watchdog Backoff Visibility (Claude Feedback #4)

In a final check of item #3 above, Claude caught a subtle multi-threading bug in `sandbox.py`:

- **Bug Identified:** `_on_solve_watchdog` executes on Python's `threading.Timer` daemon thread, whereas `rollout_llm.backoff_wait_sec` previously read `GeminiTieredRouter._trial_tls` (`threading.local()`). Consequently, while the trial worker thread saw `45.0s` of accumulated backoff, the `Timer` thread saw `0.0s` and fired without granting the backoff extension!
- **Fix Implemented (`llm_client.py` & `sandbox.py`):**
  - Replaced thread-local-only backoff storage with a thread-safe **`TrialBackoffTracker`** mutable object returned by `begin_trial_telemetry()` and registered in `GeminiTieredRouter._backoff_by_thread[thread_id]` (protected by `threading.Lock`).
  - Furthermore, while writing a real `threading.Timer` unit test, we noticed a second subtlety: if the `Timer` fires *while* `time.sleep(...)` is still mid-sleep on the trial thread, post-sleep accumulation wouldn't have added the elapsed portion yet. We therefore added live `_inflight_start = time.monotonic()` tracking inside `TrialBackoffTracker` (`begin_sleep()` / `end_sleep()`), so `tracker.value` exposes both completed sleeps **and** the live elapsed duration of any in-progress sleep across threads in real time!
  - `sandbox.py` captures `backoff_holder = rollout_llm.backoff_holder` on the trial thread before starting `solve_watchdog`, so `_on_solve_watchdog` on the `Timer` thread reads the exact live backoff (`_current_backoff_sec()`) and reschedules `solve_watchdog` cleanly.
- **Verification:** Added `test_cross_thread_backoff_tracker_visible_to_timer_thread` (`tests/test_client.py`, testing both completed and mid-flight sleeps from a real `threading.Timer` thread) and `test_watchdog_timer_thread_extends_deadline_for_trial_thread_backoff` (`tests/test_harness.py`, verifying a real `solve()` blocking across an active sleep extends past the base timeout). All **24/24 unit tests pass**.

---

### Round 5 — Upstream Harbor Compaction & `ContextLengthExceededError` Fidelity Alignment (Claude Feedback #5)

After checking `harnesses/terminus2_base/agent_loop.py` directly against upstream [`laude-institute/harbor` `terminus_2.py`](https://github.com/laude-institute/harbor/blob/main/src/harbor/agents/terminus_2/terminus_2.py) (`lines 783–1300`), Claude identified four differences between our compaction/overflow handling and upstream `Terminus-2` (also revising item #4 from Round 3 so `H0` recovers from context overflow like upstream before failing):

1. **Removed Forced Turn-23 Compaction (`summarization_turn_threshold = 0` by default):**
   - Upstream `_check_proactive_summarization` (`terminus_2.py:1171-1195`) triggers **only** on context pressure (`free_tokens < 8000`) and has no turn-count trigger. Changed `summarization_turn_threshold` default from `22` to `0`, and calibrated per-message token tracking (`msg_tokens`) from Gemini's actual API-reported `prompt_tokens` / `completion_tokens` on each turn instead of relying purely on `chars // 4`.
2. **Implemented Upstream `ContextLengthExceededError` (`LLMContextOverflowError`) Recovery Ladder (`terminus_2.py:1228-1300`):**
   - Instead of immediately ending the trial with `reward = 0.0` on `LLMContextOverflowError`, `Terminus2AgentLoop` now runs upstream's exact recovery sequence:
     1. `_unwind_messages_to_free_tokens(..., target_free_tokens=4000)` — drops the most recent `(user, assistant)` pairs until at least `4,000` tokens are free.
     2. **Fallback 1:** Runs the full 3-step subagent QA summary (`_run_three_step_summarization`).
     3. **Fallback 2:** If Fallback 1 fails, requests a short continuation summary (`"Briefly continue this task: {instruction}\n\nCurrent state: {last_1000_screen_chars}\n\nNext steps (2-3 sentences):"`).
     4. **Fallback 3:** If Fallback 2 also fails, sends `{instruction}\n\nCurrent state: {last_1000_screen_chars}` with no subagent call.
   - Scores the trial as failed (`hit_token_cap = True`, `reward = 0.0`, `infra_error = False`) **only** if all recovery fallbacks fail.
3. **Proactive Summarization Failure Preserves Full History (`terminus_2.py:1192-1194`):**
   - Removed the `[messages[0]] + messages[-4:]` slice on proactive summarization error; `Terminus2AgentLoop` now logs a warning and continues with `messages` completely unchanged, matching upstream.
4. **Documented `max_turns = 30` Budget Choice vs. Upstream Unlimited Default:**
   - Explicitly noted in `ARCHITECTURE_AND_5_VS_9_LOCI.md` and `TERMINUS2_ORIGINAL_HARNESS_EXPLAINED.md` that `max_turns = 30` is a deliberate compute-budget cap differing from upstream Harbor's unbounded default (`max_episodes = 1_000_000`), and added `test_upstream_compaction_trigger_proactive_keep_history_and_overflow_recovery` in `tests/test_harness.py` (**25/25 unit tests passing**).
