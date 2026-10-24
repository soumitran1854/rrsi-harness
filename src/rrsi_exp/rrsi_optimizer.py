"""RRSI (arXiv:2609.24972) + AIDE^2 (arXiv:2609.26457) Optimizer for Terminus-2.

Paper-Faithful v0.4.0 Implementation (`papers/rrsi.pdf` Algorithms 1 & 2, Table 5):
1. Cosine-Annealed Atomic Edit Budget (`rrsi.pdf` Eq. 4 & 9, Table 5):
   b_t = floor(b_min + (b_max - b_min) * 0.5 * (1 + cos(pi * t / (T - 1))))
   with b_max=4, b_min=1 over T=num_iterations rounds (default T=20 in Table 5),
   annealing from b_max=4 at round 1 down to b_min=1 at round T.
2. Full 5-Locus Parent Inspection & Strict `edited_loci` Application:
   - Shows all 5 parent loci (`system_prompt_template`, `completion_gate_prompt`,
     `summarization_prompt`, `observation_interceptor_code`, and full `skills`
     definitions) to the Proposer (`gemini-4-argon`).
   - Enforces the edit budget `b_t` on `proposal["edited_loci"]` BEFORE applying
     edits and applies ONLY the loci declared in `edited_loci[:b_t]`.
3. Anti-Gaming Structural Novelty (`nu_t(H')`):
   - Derives `candidate.edited_components` strictly and exclusively from
     `actually_changed_loci` via the 1-to-1 `LOCUS_TO_RRSI_COMPONENT` mapping,
     never trusting self-reported `targeted_components` or component aliases.
4. Full Edit History Shown to Proposer (`rrsi.pdf` Eq. 10, AIDE^2 Eq. 3):
   L_t = {(t_i, l_i, h_i, d_i, delta_S_i, delta_C_i, a_i)} so the Proposer has
   full empirical feedback for Evidence-Aware Credit Assignment and Lasso/L1
   Structural Pruning. (Optional `hide_scores_from_proposer=True` remains
   available for hybrid ablations.)
5. Structured Exploration with Stall Detection (`rrsi.pdf` Algorithm 1, Eq. 13):
   Stall indicator sigma_t = I[S_hat_t - S_hat_{max(0, t-w)} <= delta] over
   window w=3. Generates m=2 candidates per round, reserving m_draft=1 slot for
   untried components U_t = K \\ T_t when stalled.
6. Lasso/L1-Style Structural Pruning Window (`rrsi.pdf` Eq. 11 & 14):
   Over window n_prune=4, components with best recent gain g_t(l) <= 0 form
   B_t = {l in T_t : g_t(l) <= 0} and are passed to the Proposer as explicit
   deletion/revert targets. Pre-rollout simplicity pruning runs BEFORE trials
   so the scored harness is identical to the kept/diffed harness.
7. RRSI Noise-Band Acceptance Gate (`rrsi.pdf` Algorithm 2, Eq. 5, 7, 15-17, Table 5):
   - Noise band delta=0.017 (calibrated via half-splitting repeated H0 runs in
     `calibrate_noise_band_delta()`).
   - Stability floor: S_hat(H') >= S* - delta.
   - Gain clears noise band (delta_S > delta): admissible iff
     delta_C <= beta_0 + beta_1 * delta_S (beta_0=0.10, beta_1=44.5).
   - Inside noise band (delta_S <= delta): admissible iff
     w_s * delta_S - w_c * delta_C + w_n * nu_t(H') > 0
     (Table 5 specifies w_s=0.0 for coding; w_c=1.0 and w_n=0.10 are explicit
     repository defaults for Eq. 17).
   - Task-clustered paired bootstrap 95% CI (10,000 resamples, `rrsi.pdf`
     Appendix E.2) and sign-flip permutation p-value are logged as diagnostics.
8. Live-Run Reliability & Crash Safety:
   - Excludes `(task_id, seed)` pairs with external `infra_error=True` from BOTH
     arms in `compute_rrsi_acceptance_gate()`, while scoring harness/model
     validation failures (`MAX_TOKENS`, invalid JSON) as `0.0`.
   - Catches transient `LLMInfrastructureError` / `LLMResponseValidationError`
     in `propose_candidate()` so a single failed proposal never aborts the run.
   - Writes full resumable checkpoints (`champion`, `archive`, `edit_history`,
     `s_star`) and supports `--resume`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from dataclasses import asdict, dataclass
import difflib
import itertools
import json
import math
from pathlib import Path
import random
from typing import Any, Literal, Sequence

from rrsi_exp.gemini_tiered_client import (
    GeminiTieredRouter,
    LLMConfigurationError,
    LLMInfrastructureError,
    LLMResponseValidationError,
    ModelTier,
)
from rrsi_exp.terminus2_local_harness import (
    LOCUS_TO_RRSI_COMPONENT,
    RRSI_COMPONENTS,
    RRSI_COMPONENT_TO_LOCUS,
    RRSI_STRUCTURAL_COMPONENTS,
    SkillDocument,
    TerminalBenchTask,
    Terminus2HarnessConfig,
    Terminus2LocalRunner,
    TrajectoryRecord,
)

HARNESS_LOCI: tuple[str, ...] = (
    "completion_gate_prompt",
    "observation_interceptor_code",
    "skills",
    "system_prompt_template",
    "summarization_prompt",
)


@dataclass
class RRSIRegularizationConfig:
  """Hyperparameters from RRSI Table 5 (Coding Domain, p. 22) + explicit repo defaults.

  Paper-Specified Parameters (`papers/rrsi.pdf` Table 5, p. 22):
  - `total_rounds` (T) = 20
  - `trials_per_task_k` (k) = 2
  - `b_max` = 4, `b_min` = 1
  - `candidates_per_round_m` (m) = 2, `exploratory_slots_m_draft` (m_draft) = 1
  - `noise_band_delta` (delta) = 0.017
  - `stall_window_w` (w) = 3, `prune_window_n` (n_prune) = 4
  - `cost_base_allowance_beta0` (beta_0) = 0.10, `cost_gain_slope_beta1` (beta_1) = 44.5
  - `within_band_score_weight_ws` (w_s) = 0.0 (coding domain)

  Explicit Repository Defaults / Assumptions (for Eq. 17 where Table 5 states w_c, w_n > 0):
  - `within_band_cost_weight_wc` (w_c) = 1.0
  - `within_band_novelty_weight_wn` (w_n) = 0.10
  """

  # Schedule & evaluation budget (Table 5: T=20, k=2, b_min=1, b_max=4)
  total_rounds: int = 20
  trials_per_task_k: int = 2
  b_max: int = 4
  b_min: int = 1
  candidates_per_round_m: int = 2
  exploratory_slots_m_draft: int = 1

  # Noise band & stall/pruning windows (Table 5: delta=0.017, w=3, n_prune=4)
  noise_band_delta: float = 0.017
  stall_window_w: int = 3
  prune_window_n: int = 4

  # Cost-control & within-band admissibility (Table 5: beta_0=0.10, beta_1=44.5, w_s=0.0)
  cost_base_allowance_beta0: float = 0.10
  cost_gain_slope_beta1: float = 44.5
  within_band_score_weight_ws: float = 0.0
  # Explicit repository defaults for Eq. 17 (Table 5 specifies w_s=0, w_c>0, w_n>0):
  within_band_cost_weight_wc: float = 1.0
  within_band_novelty_weight_wn: float = 0.10

  # Guardrails & execution settings
  max_skills_cap: int = 5
  leakage_reject_threshold: float = 0.20
  max_infra_error_rate: float = 0.20
  max_parallel_trials: int = 4
  enable_llm_gate_pruner: bool = True
  hide_scores_from_proposer: bool = False
  evaluation_mode: Literal["rrsi", "hybrid_three_split"] = "rrsi"
  proposer_tier: ModelTier = "argon"
  critic_tier: ModelTier = "pro"
  pruner_tier: ModelTier = "pro"


@dataclass
class EditHistoryRecord:
  """Single atomic edit entry in RRSI's historical ledger L_t (Eq. 10, p. 21)."""

  round_idx: int
  candidate_version: str
  component: str
  locus: str
  hypothesis: str
  diff_summary: str
  delta_s: float
  delta_c: float
  accepted: int  # 1 or 0
  rejection_category: str = "accepted"


@dataclass
class RRSIGateResult:
  """Result of RRSI Algorithm 2 acceptance evaluation + Appendix E.2 diagnostics."""

  passed: bool
  admissibility_branch: str  # "above_noise_band", "within_noise_band", "rejected_*"
  incumbent_score: float
  candidate_score: float
  s_star_before: float
  delta_s: float
  noise_band_delta: float
  passes_stability_floor: bool
  incumbent_mean_tokens: float
  candidate_mean_tokens: float
  delta_c: float
  allowed_delta_c: float
  structural_novelty_nu: int
  within_band_utility: float
  num_tasks_evaluated: int
  num_valid_pairs: int
  num_excluded_infra_pairs: int
  infra_abort: bool
  num_tasks_improved: int
  num_tasks_degraded: int
  # Logged statistical diagnostics (non-blocking, Appendix E.2)
  bootstrap_ci_low: float
  bootstrap_ci_high: float
  p_value_perm: float
  task_diffs: dict[str, float]
  gate_reason: str


@dataclass
class IterationAuditEntry:
  """Transparent per-candidate record written to `audit_log.jsonl`."""

  iteration: int
  candidate_slot: int
  parent_version: str
  candidate_version: str
  edit_budget_b_t: int
  stalled_sigma_t: int
  unproductive_components_b_t: list[str]
  targeted_components: list[str]
  actually_changed_loci: list[str]
  actually_changed_components: list[str]
  evolve_mean_reward: float
  incumbent_evolve_reward: float
  s_star: float
  delta_s: float
  noise_band_delta: float
  delta_c: float
  structural_novelty_nu: int
  mean_policy_tokens: float
  incumbent_policy_tokens: float
  bootstrap_ci_95: list[float]
  p_value_perm: float
  num_valid_pairs: int
  num_excluded_infra_pairs: int
  leakage_score: float
  leakage_reasons: str
  accepted: bool
  promoted_to_incumbent: bool
  outcome_category: str
  rejection_reason: str
  mutation_summary: str
  diff_file: str
  overfitting_caught_in_act: bool


def compute_cosine_edit_budget(
    round_idx: int,
    total_rounds: int = 20,
    b_min: int = 1,
    b_max: int = 4,
) -> int:
  """RRSI Eq. 4 & Eq. 9 cosine-annealed atomic edit budget b_t.

  For 1-indexed `round_idx` in `{1, ..., total_rounds}` (where `t = round_idx - 1`
  runs from `0` to `total_rounds - 1`):
    b_t = floor(b_min + (b_max - b_min) * 0.5 * (1 + cos(pi * t / max(1, total_rounds - 1))))
  so round 1 starts at `b_max` and the final round `total_rounds` reaches `b_min`,
  even on short runs (e.g. `total_rounds = 5` gives `4, 3, 2, 1, 1`).
  """
  if total_rounds <= 1:
    return b_min
  t = max(0, round_idx - 1)
  denom = max(1, total_rounds - 1)
  if t >= denom:
    return b_min
  cosine_factor = 0.5 * (1.0 + math.cos(math.pi * t / denom))
  b_t = int(math.floor(b_min + (b_max - b_min) * cosine_factor))
  return max(b_min, min(b_max, b_t))


def _exact_sign_flip_permutation_p_value(task_diffs: list[float]) -> float:
  """Computes exact one-sided sign-flip permutation p-value across M tasks."""
  m = len(task_diffs)
  if m == 0:
    return 1.0
  obs_mean = sum(task_diffs) / m
  if obs_mean <= 0.0:
    return 1.0

  if m <= 16:
    total = 1 << m
    ge_count = 0
    for signs in itertools.product((-1.0, 1.0), repeat=m):
      flipped_mean = sum(s * d for s, d in zip(signs, task_diffs)) / m
      if flipped_mean >= obs_mean - 1e-12:
        ge_count += 1
    return ge_count / total

  rng = random.Random(42)
  n_samples = 10000
  ge_count = 1
  for _ in range(n_samples - 1):
    flipped_mean = (
        sum((1.0 if rng.random() < 0.5 else -1.0) * d for d in task_diffs) / m
    )
    if flipped_mean >= obs_mean - 1e-12:
      ge_count += 1
  return ge_count / n_samples


def compute_paired_bootstrap_ci(
    task_diffs: Sequence[float],
    n_resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
  """RRSI Appendix E.2 (Table 6): 10,000-resample paired task-level bootstrap CI."""
  m = len(task_diffs)
  if m == 0:
    return 0.0, 0.0
  if m == 1:
    return float(task_diffs[0]), float(task_diffs[0])

  rng = random.Random(seed)
  means: list[float] = []
  for _ in range(n_resamples):
    sample_sum = 0.0
    for _ in range(m):
      sample_sum += task_diffs[rng.randrange(m)]
    means.append(sample_sum / m)
  means.sort()
  alpha = (1.0 - confidence) / 2.0
  low_idx = max(0, min(n_resamples - 1, int(math.floor(alpha * n_resamples))))
  high_idx = max(
      0, min(n_resamples - 1, int(math.ceil((1.0 - alpha) * n_resamples)) - 1)
  )
  return round(means[low_idx], 4), round(means[high_idx], 4)


def calibrate_noise_band_delta(
    h0_trajectories: Sequence[TrajectoryRecord],
    n_splits: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
  """Calibrates the empirical noise band delta from repeated H0 runs (`rrsi.pdf` Sec 3.3).

  Given repeated H0 trials across tasks (with >= 2 valid trials per task),
  repeatedly splits each task's trials into two equal halves A and B and
  measures |S_hat_A(H0) - S_hat_B(H0)|.
  """
  by_task: dict[str, list[float]] = {}
  for tr in h0_trajectories:
    if tr.infra_error:
      continue
    by_task.setdefault(tr.task_id, []).append(float(tr.reward))

  valid_tasks = {tid: scores for tid, scores in by_task.items() if len(scores) >= 2}
  if not valid_tasks:
    return {
        "calibrated_delta": 0.017,
        "num_tasks": len(by_task),
        "mean_h0_score": 0.0,
        "note": "Insufficient repeated trials per task (<2); defaulting to Table 5 delta=0.017.",
    }

  rng = random.Random(seed)
  half_diffs: list[float] = []
  for _ in range(n_splits):
    half_a_task_means: list[float] = []
    half_b_task_means: list[float] = []
    for _, scores in sorted(valid_tasks.items()):
      shuffled = list(scores)
      rng.shuffle(shuffled)
      mid = max(1, len(shuffled) // 2)
      half_a = shuffled[:mid]
      half_b = shuffled[mid : 2 * mid]
      half_a_task_means.append(sum(half_a) / len(half_a))
      half_b_task_means.append(sum(half_b) / len(half_b))
    s_a = sum(half_a_task_means) / len(half_a_task_means)
    s_b = sum(half_b_task_means) / len(half_b_task_means)
    half_diffs.append(abs(s_a - s_b))

  mean_abs_diff = sum(half_diffs) / len(half_diffs)
  mean_h0 = sum(
      sum(scores) / len(scores) for scores in valid_tasks.values()
  ) / len(valid_tasks)
  calibrated_delta = round(max(mean_abs_diff, 0.017), 4)
  return {
      "calibrated_delta": calibrated_delta,
      "empirical_half_split_mad": round(mean_abs_diff, 4),
      "num_tasks": len(valid_tasks),
      "mean_h0_score": round(mean_h0, 4),
  }


def compute_rrsi_acceptance_gate(
    incumbent_trajs: Sequence[TrajectoryRecord],
    candidate_trajs: Sequence[TrajectoryRecord],
    s_star: float,
    candidate_components: Sequence[str],
    accepted_component_counts: dict[str, int],
    config: RRSIRegularizationConfig,
) -> RRSIGateResult:
  """Implements RRSI Algorithm 2 (p. 20) & Eq. 5, 7, 15-17 with infra-error exclusion.

  1. Pairs incumbent and candidate trials by `(task_id, seed)`.
  2. Excludes any `(task_id, seed)` pair where EITHER arm had `infra_error=True`
     (external API/network failure after retries). Note that harness/model
     validation errors (`MAX_TOKENS`, invalid JSON) set `infra_error=False` and
     are scored as `0.0`.
  3. Checks stability floor: S_hat(H') >= S* - delta (Eq. 5).
  4. Checks gain-dependent cost rule (Eq. 7) when delta_S > delta:
       delta_C <= beta_0 + beta_1 * delta_S
     or within-band fallback rule (Eq. 17) when delta_S <= delta:
       w_s * delta_S - w_c * delta_C + w_n * nu_t(H') > 0
  """
  inc_by_pair: dict[tuple[str, int], TrajectoryRecord] = {
      (tr.task_id, tr.seed): tr for tr in incumbent_trajs
  }
  cand_by_pair: dict[tuple[str, int], TrajectoryRecord] = {
      (tr.task_id, tr.seed): tr for tr in candidate_trajs
  }
  all_pair_keys = sorted(set(inc_by_pair.keys()) & set(cand_by_pair.keys()))
  total_pairs = len(all_pair_keys)

  valid_inc_by_task: dict[str, list[TrajectoryRecord]] = {}
  valid_cand_by_task: dict[str, list[TrajectoryRecord]] = {}
  excluded_infra_pairs = 0
  valid_pairs = 0

  for key in all_pair_keys:
    inc_tr = inc_by_pair[key]
    cand_tr = cand_by_pair[key]
    if inc_tr.infra_error or cand_tr.infra_error:
      excluded_infra_pairs += 1
      continue
    valid_pairs += 1
    valid_inc_by_task.setdefault(key[0], []).append(inc_tr)
    valid_cand_by_task.setdefault(key[0], []).append(cand_tr)

  infra_rate = (excluded_infra_pairs / total_pairs) if total_pairs > 0 else 1.0
  common_tasks = sorted(valid_inc_by_task.keys())
  m = len(common_tasks)

  if m == 0 or infra_rate > config.max_infra_error_rate:
    return RRSIGateResult(
        passed=False,
        admissibility_branch="rejected_infra_error",
        incumbent_score=0.0,
        candidate_score=0.0,
        s_star_before=s_star,
        delta_s=0.0,
        noise_band_delta=config.noise_band_delta,
        passes_stability_floor=False,
        incumbent_mean_tokens=0.0,
        candidate_mean_tokens=0.0,
        delta_c=0.0,
        allowed_delta_c=0.0,
        structural_novelty_nu=0,
        within_band_utility=0.0,
        num_tasks_evaluated=m,
        num_valid_pairs=valid_pairs,
        num_excluded_infra_pairs=excluded_infra_pairs,
        infra_abort=True,
        num_tasks_improved=0,
        num_tasks_degraded=0,
        bootstrap_ci_low=0.0,
        bootstrap_ci_high=0.0,
        p_value_perm=1.0,
        task_diffs={},
        gate_reason=(
            f"Aborted due to infrastructure errors: {excluded_infra_pairs}/{total_pairs} "
            f"pairs failed ({infra_rate:.1%} > {config.max_infra_error_rate:.1%})."
        ),
    )

  inc_task_scores: list[float] = []
  cand_task_scores: list[float] = []
  inc_task_tokens: list[float] = []
  cand_task_tokens: list[float] = []
  task_diffs: dict[str, float] = {}
  num_improved = 0
  num_degraded = 0

  for tid in common_tasks:
    i_trs = valid_inc_by_task[tid]
    c_trs = valid_cand_by_task[tid]
    i_score = sum(t.reward for t in i_trs) / len(i_trs)
    c_score = sum(t.reward for t in c_trs) / len(c_trs)
    i_tok = sum(t.policy_tokens for t in i_trs) / len(i_trs)
    c_tok = sum(t.policy_tokens for t in c_trs) / len(c_trs)
    inc_task_scores.append(i_score)
    cand_task_scores.append(c_score)
    inc_task_tokens.append(i_tok)
    cand_task_tokens.append(c_tok)
    diff = c_score - i_score
    task_diffs[tid] = round(diff, 4)
    if diff > 1e-9:
      num_improved += 1
    elif diff < -1e-9:
      num_degraded += 1

  inc_score = sum(inc_task_scores) / m
  cand_score = sum(cand_task_scores) / m
  delta_s = cand_score - inc_score

  inc_tokens = sum(inc_task_tokens) / m
  cand_tokens = sum(cand_task_tokens) / m
  delta_c = (cand_tokens - inc_tokens) / max(inc_tokens, 1.0)

  # Structural novelty nu_t(H') (`rrsi.pdf` Eq. 15)
  # Computed strictly from candidate_components (which are derived 1-to-1 from
  # actually_changed_loci, never from self-reported targeted_components).
  cand_comp_set = set(candidate_components)
  structural_novelty_nu = sum(
      1
      for comp in RRSI_STRUCTURAL_COMPONENTS
      if comp in cand_comp_set and accepted_component_counts.get(comp, 0) == 0
  )

  # Logged diagnostics (Appendix E.2)
  diffs_list = [cand_task_scores[i] - inc_task_scores[i] for i in range(m)]
  ci_low, ci_high = compute_paired_bootstrap_ci(diffs_list)
  p_perm = _exact_sign_flip_permutation_p_value(diffs_list)

  delta = config.noise_band_delta
  effective_s_star = max(s_star, inc_score)
  passes_floor = cand_score >= (effective_s_star - delta - 1e-9)

  allowed_delta_c = (
      config.cost_base_allowance_beta0 + config.cost_gain_slope_beta1 * max(0.0, delta_s)
  )
  within_band_utility = (
      config.within_band_score_weight_ws * delta_s
      - config.within_band_cost_weight_wc * delta_c
      + config.within_band_novelty_weight_wn * structural_novelty_nu
  )

  if not passes_floor:
    passed = False
    branch = "rejected_stability_floor"
    reason = (
        f"Violated stability floor (Eq. 5): S_hat(H')={cand_score:.3f} < "
        f"S*-delta={effective_s_star - delta:.3f} (S*={effective_s_star:.3f}, delta={delta:.3f})."
    )
  elif delta_s > delta:
    if delta_c <= allowed_delta_c + 1e-9:
      passed = True
      branch = "above_noise_band"
      reason = (
          f"Accepted above noise band (Eq. 7): delta_S=+{delta_s:.3f} > delta={delta:.3f} "
          f"and delta_C={delta_c:+.3f} <= {allowed_delta_c:+.3f}."
      )
    else:
      passed = False
      branch = "rejected_cost_growth"
      reason = (
          f"Cleared noise band (delta_S=+{delta_s:.3f} > {delta:.3f}) but exceeded "
          f"cost allowance (Eq. 7): delta_C={delta_c:+.3f} > {allowed_delta_c:+.3f}."
      )
  else:
    if within_band_utility > 1e-9:
      passed = True
      branch = "within_noise_band"
      reason = (
          f"Accepted within noise band (Eq. 17): delta_S={delta_s:+.3f} in [-delta, delta], "
          f"utility={within_band_utility:+.3f} > 0 (delta_C={delta_c:+.3f}, nu_t={structural_novelty_nu})."
      )
    else:
      passed = False
      branch = "rejected_within_noise_band"
      reason = (
          f"Rejected within noise band (Eq. 17): delta_S={delta_s:+.3f} <= delta={delta:.3f} "
          f"and within-band utility={within_band_utility:+.3f} <= 0 "
          f"(delta_C={delta_c:+.3f}, nu_t={structural_novelty_nu})."
      )

  return RRSIGateResult(
      passed=passed,
      admissibility_branch=branch,
      incumbent_score=round(inc_score, 4),
      candidate_score=round(cand_score, 4),
      s_star_before=round(effective_s_star, 4),
      delta_s=round(delta_s, 4),
      noise_band_delta=round(delta, 4),
      passes_stability_floor=passes_floor,
      incumbent_mean_tokens=round(inc_tokens, 1),
      candidate_mean_tokens=round(cand_tokens, 1),
      delta_c=round(delta_c, 4),
      allowed_delta_c=round(allowed_delta_c, 4),
      structural_novelty_nu=structural_novelty_nu,
      within_band_utility=round(within_band_utility, 4),
      num_tasks_evaluated=m,
      num_valid_pairs=valid_pairs,
      num_excluded_infra_pairs=excluded_infra_pairs,
      infra_abort=False,
      num_tasks_improved=num_improved,
      num_tasks_degraded=num_degraded,
      bootstrap_ci_low=ci_low,
      bootstrap_ci_high=ci_high,
      p_value_perm=round(p_perm, 4),
      task_diffs=task_diffs,
      gate_reason=reason,
  )


def detect_changed_loci(
    parent: Terminus2HarnessConfig, candidate: Terminus2HarnessConfig
) -> list[str]:
  """Compares `candidate` against `parent` and returns the exact loci that changed."""
  changed: list[str] = []
  if (
      candidate.completion_gate_prompt.strip()
      != parent.completion_gate_prompt.strip()
  ):
    changed.append("completion_gate_prompt")
  if (
      candidate.observation_interceptor_code.strip()
      != parent.observation_interceptor_code.strip()
  ):
    changed.append("observation_interceptor_code")
  parent_skills = [(s.name, s.description, s.body_markdown) for s in parent.skills]
  cand_skills = [(s.name, s.description, s.body_markdown) for s in candidate.skills]
  if cand_skills != parent_skills:
    changed.append("skills")
  if (
      candidate.system_prompt_template.strip()
      != parent.system_prompt_template.strip()
  ):
    changed.append("system_prompt_template")
  if (
      candidate.summarization_prompt.strip()
      != parent.summarization_prompt.strip()
  ):
    changed.append("summarization_prompt")
  return changed


def revert_Single_locus(
    candidate: Terminus2HarnessConfig,
    parent: Terminus2HarnessConfig,
    locus: str,
) -> Terminus2HarnessConfig:
  """Returns a copy of `candidate` with `locus` reverted back to `parent`."""
  reverted = copy.deepcopy(candidate)
  if locus == "completion_gate_prompt":
    reverted.completion_gate_prompt = parent.completion_gate_prompt
  elif locus == "observation_interceptor_code":
    reverted.observation_interceptor_code = parent.observation_interceptor_code
  elif locus == "skills":
    reverted.skills = copy.deepcopy(parent.skills)
  elif locus == "system_prompt_template":
    reverted.system_prompt_template = parent.system_prompt_template
  elif locus == "summarization_prompt":
    reverted.summarization_prompt = parent.summarization_prompt
  reverted.edited_loci = detect_changed_loci(parent, reverted)
  return reverted


def deterministic_leakage_scan(
    candidate: Terminus2HarnessConfig,
    all_tasks: Sequence[TerminalBenchTask],
) -> list[str]:
  """Deterministic case-insensitive scanner across all 5 harness loci."""
  skills_blob = "\n".join(s.to_markdown() for s in candidate.skills)
  full_harness_blob = "\n".join([
      candidate.system_prompt_template,
      candidate.completion_gate_prompt,
      candidate.summarization_prompt,
      candidate.observation_interceptor_code,
      skills_blob,
  ]).lower()

  forbidden_tokens: set[str] = set()
  for task in all_tasks:
    forbidden_tokens.add(task.task_id.lower())
    for tok in task.forbidden_leak_tokens:
      if len(tok.strip()) >= 3:
        forbidden_tokens.add(tok.strip().lower())

  matched: list[str] = []
  for tok in sorted(forbidden_tokens):
    if tok in full_harness_blob:
      matched.append(tok)
  return matched


class RRSIHarnessOptimizer:
  """Outer-loop RRSI + AIDE^2 evolutionary optimizer for `Terminus2HarnessConfig`."""

  def __init__(
      self,
      router: GeminiTieredRouter,
      runner: Terminus2LocalRunner,
      config: RRSIRegularizationConfig | None = None,
      work_dir: Path | None = None,
  ):
    self.router = router
    self.runner = runner
    self.config = config or RRSIRegularizationConfig()
    self.work_dir = (work_dir or Path.cwd()).resolve()
    self.runs_dir = self.work_dir / "runs"
    self.diffs_dir = self.work_dir / "diffs"
    self.checkpoints_dir = self.work_dir / "checkpoints"
    self.audit_log_path = self.work_dir / "audit_log.jsonl"
    for d in (self.work_dir, self.runs_dir, self.diffs_dir, self.checkpoints_dir):
      d.mkdir(parents=True, exist_ok=True)
    # Lock the runner's workspace path guard to `self.runs_dir`
    self.runner.allowed_runs_root = self.runs_dir

    self.archive: list[Terminus2HarnessConfig] = []
    self.audit_log: list[IterationAuditEntry] = []
    self.edit_history: list[EditHistoryRecord] = []
    self.accepted_component_counts: dict[str, int] = {
        comp: 0 for comp in RRSI_COMPONENTS
    }
    self.score_history: list[float] = []
    self.s_star: float = 0.0

  def compute_stall_and_exploration_state(
      self, round_idx: int
  ) -> tuple[int, list[str], list[str]]:
    """Computes stall indicator sigma_t (Eq. 13), untried U_t, and unproductive B_t (Eq. 14)."""
    # 1. Stall indicator sigma_t = I[S_hat_t - S_hat_{max(0, t-w)} <= delta]
    sigma_t = 0
    if len(self.score_history) >= 2:
      current_s = self.score_history[-1]
      lookback_idx = max(0, len(self.score_history) - 1 - self.config.stall_window_w)
      past_s = self.score_history[lookback_idx]
      if (current_s - past_s) <= self.config.noise_band_delta + 1e-9:
        sigma_t = 1

    # 2. Tried components T_t and untried components U_t = K \ T_t
    tried_components = {rec.component for rec in self.edit_history}
    untried_u_t = [c for c in RRSI_COMPONENTS if c not in tried_components]

    # 3. Unproductive components B_t = {l in T_t : g_t(l) <= 0} over window n_prune
    unproductive_b_t: list[str] = []
    for comp in sorted(tried_components):
      recent_gains = [
          rec.delta_s
          for rec in self.edit_history
          if rec.component == comp
          and (round_idx - rec.round_idx) <= self.config.prune_window_n
      ]
      if recent_gains and max(recent_gains) <= 0.0:
        unproductive_b_t.append(comp)

    return sigma_t, untried_u_t, unproductive_b_t

  def save_harness_diff(
      self, parent: Terminus2HarnessConfig, candidate: Terminus2HarnessConfig
  ) -> str:
    parent_txt = json.dumps(parent.to_dict(), indent=2, sort_keys=True).splitlines(
        keepends=True
    )
    cand_txt = json.dumps(candidate.to_dict(), indent=2, sort_keys=True).splitlines(
        keepends=True
    )
    diff_lines = list(
        difflib.unified_diff(
            parent_txt,
            cand_txt,
            fromfile=f"{parent.version}.json",
            tofile=f"{candidate.version}.json",
        )
    )
    diff_filename = f"{parent.version}_to_{candidate.version}.patch"
    (self.diffs_dir / diff_filename).write_text("".join(diff_lines))
    return diff_filename

  def evaluate_cohort(
      self,
      harness: Terminus2HarnessConfig,
      tasks: Sequence[TerminalBenchTask],
      split_tag: str,
      seeds: Sequence[int] = (0,),
  ) -> list[TrajectoryRecord]:
    """Evaluates `harness` across `tasks x seeds` using bounded parallelism."""
    jobs: list[tuple[TerminalBenchTask, int, Path]] = []
    for task in tasks:
      for s in seeds:
        ws = (
            self.runs_dir
            / f"{split_tag}_{harness.version}_{task.task_id}_s{s}"
        )
        jobs.append((task, s, ws))

    records: list[TrajectoryRecord] = []
    max_workers = max(1, min(self.config.max_parallel_trials, len(jobs)))
    if max_workers == 1:
      for task, s, ws in jobs:
        records.append(self.runner.run_trial(harness, task, ws, seed=s))
    else:
      with ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_map = {
            pool.submit(self.runner.run_trial, harness, task, ws, s): (
                task.task_id,
                s,
            )
            for task, s, ws in jobs
        }
        for fut in as_completed(fut_map):
          records.append(fut.result())

    records.sort(key=lambda r: (r.task_id, r.seed))
    return records

  def propose_candidate(
      self,
      parent: Terminus2HarnessConfig,
      evolve_trajectories: list[TrajectoryRecord],
      round_idx: int,
      candidate_slot: int,
      new_version: str,
      b_t: int,
      sigma_t: int,
      untried_u_t: list[str],
      unproductive_b_t: list[str],
  ) -> Terminus2HarnessConfig:
    """Calls `gemini-4-argon` with all 5 parent loci, RRSI Eq. 10 history, and budget b_t."""
    failure_summaries = []
    for tr in evolve_trajectories:
      if not tr.passed and not tr.infra_error:
        last_out = (
            tr.steps[-1].intercepted_terminal_output[-400:] if tr.steps else ""
        )
        failure_summaries.append({
            "task_id": tr.task_id,
            "seed": tr.seed,
            "turns_taken": tr.total_turns,
            "verification_failure": tr.verification_message,
            "final_terminal_tail": last_out,
        })

    # RRSI Eq. 10: Full edit history L_t (or blind history if explicitly configured)
    history_payload = []
    for rec in self.edit_history[-12:]:
      entry: dict[str, Any] = {
          "round": rec.round_idx,
          "candidate": rec.candidate_version,
          "component": rec.component,
          "locus": rec.locus,
          "hypothesis": rec.hypothesis,
          "accepted": rec.accepted,
          "category": rec.rejection_category,
      }
      if not self.config.hide_scores_from_proposer:
        entry["delta_S"] = rec.delta_s
        entry["delta_C"] = rec.delta_c
      history_payload.append(entry)

    exploratory_directive = ""
    if (
        sigma_t == 1
        and candidate_slot <= self.config.exploratory_slots_m_draft
        and untried_u_t
    ):
      exploratory_directive = (
          f"\n- STALL DETECTED (sigma_t=1): This exploratory candidate slot MUST "
          f"target at least one untried component from U_t={untried_u_t}."
      )

    pruning_directive = ""
    if unproductive_b_t:
      pruning_directive = (
          f"\n- LASSO/L1 STRUCTURAL PRUNING (Eq. 14): Components B_t={unproductive_b_t} "
          "achieved <= 0 gain over the recent pruning window. Prefer reverting or "
          "simplifying edits in B_t."
      )

    parent_skills_json = json.dumps(
        [
            {
                "name": s.name,
                "description": s.description,
                "body_markdown": s.body_markdown,
            }
            for s in parent.skills
        ],
        indent=2,
    )

    proposer_prompt = (
        f"You are the RRSI Meta-Architect (`gemini-4-argon`) evolving a Terminus-2 "
        f"Agent Harness from {parent.version} -> {new_version} (Round {round_idx}, Slot {candidate_slot}).\n\n"
        f"RRSI REGULARIZATION CONSTRAINTS (arXiv:2609.24972):\n"
        f"- Cosine Atomic Edit Budget b_t = {b_t}: you may list AT MOST {b_t} loci in `edited_loci`, "
        f"and ONLY loci listed in `edited_loci[:{b_t}]` will be applied.\n"
        f"- Valid Terminus-2 loci: {list(HARNESS_LOCI)}.\n"
        f"- 1-to-1 Locus-to-Component Mapping: {json.dumps(LOCUS_TO_RRSI_COMPONENT)}.\n"
        f"- Anti-Overfitting Rule: NEVER reference task-specific filenames, URLs, "
        f"endpoints, or expected numeric outputs. Only propose generalizable Linux "
        f"CLI engineering, self-verification, and observation plumbing mechanisms."
        f"{exploratory_directive}{pruning_directive}\n\n"
        f"HISTORICAL EDIT LEDGER L_t (Eq. 10):\n"
        f"{json.dumps(history_payload, indent=2)}\n\n"
        f"CURRENT PARENT HARNESS ({parent.version}) — ALL 5 LOCI:\n"
        f"1. system_prompt_template:\n{parent.system_prompt_template}\n\n"
        f"2. completion_gate_prompt:\n{parent.completion_gate_prompt}\n\n"
        f"3. summarization_prompt:\n{parent.summarization_prompt}\n\n"
        f"4. observation_interceptor_code:\n{parent.observation_interceptor_code}\n\n"
        f"5. skills:\n{parent_skills_json}\n\n"
        f"DIAGNOSED EVOLVE-SET FAILURES ({len(failure_summaries)} failed trials):\n"
        f"{json.dumps(failure_summaries[:8], indent=2)}\n\n"
        "Return a JSON object with keys:\n"
        '- "mutation_summary": concise falsifiable hypothesis and explanation\n'
        '- "targeted_components": list of RRSI components from K\n'
        '- "edited_loci": list of modified Terminus-2 loci (at most b_t; ONLY these loci are applied)\n'
        '- "completion_gate_prompt": updated completion gate string (must preserve {terminal_output})\n'
        '- "observation_interceptor_code": updated Python function `def intercept_observation(terminal_output: str, turn_idx: int) -> str:`\n'
        '- "system_prompt_template": updated system prompt (must preserve {instruction}, {terminal_state}, and {skills_section})\n'
        '- "summarization_prompt": updated summarization prompt (must preserve {history})\n'
        '- "skills": list of {"name", "description", "body_markdown"} objects\n'
    )

    res = self.router.generate(
        tier=self.config.proposer_tier,
        prompt=proposer_prompt,
        temperature=0.2,
        json_mode=True,
        required_json_keys=(
            "mutation_summary",
            "edited_loci",
        ),
        seed=round_idx * 1000 + candidate_slot * 100 + 1,
        call_tag=f"propose:{parent.version}->{new_version}",
    )
    proposal = res.parsed_json or {}

    candidate = parent.clone(new_version)
    candidate.mutation_summary = str(
        proposal.get("mutation_summary", "RRSI candidate mutation")
    )

    # P0 #3 Fix: Parse declared_loci in order, enforce budget b_t on declared_loci
    # BEFORE applying edits, and apply ONLY the loci in allowed_declared_loci.
    raw_declared = proposal.get("edited_loci") or []
    declared_loci: list[str] = []
    if isinstance(raw_declared, list):
      for loc in raw_declared:
        loc_str = str(loc)
        if loc_str in HARNESS_LOCI and loc_str not in declared_loci:
          declared_loci.append(loc_str)
    allowed_declared_loci = set(declared_loci[:b_t])

    if (
        "completion_gate_prompt" in allowed_declared_loci
        and proposal.get("completion_gate_prompt")
    ):
      candidate.completion_gate_prompt = str(proposal["completion_gate_prompt"])
    if (
        "observation_interceptor_code" in allowed_declared_loci
        and proposal.get("observation_interceptor_code")
    ):
      candidate.observation_interceptor_code = str(
          proposal["observation_interceptor_code"]
      )
    if (
        "system_prompt_template" in allowed_declared_loci
        and proposal.get("system_prompt_template")
    ):
      candidate.system_prompt_template = str(proposal["system_prompt_template"])
    if (
        "summarization_prompt" in allowed_declared_loci
        and proposal.get("summarization_prompt")
    ):
      candidate.summarization_prompt = str(proposal["summarization_prompt"])
    if (
        "skills" in allowed_declared_loci
        and "skills" in proposal
        and isinstance(proposal["skills"], list)
    ):
      candidate.skills = [
          SkillDocument(
              name=str(s.get("name", "skill")),
              description=str(s.get("description", "")),
              body_markdown=str(s.get("body_markdown", "")),
          )
          for s in proposal["skills"]
          if isinstance(s, dict)
      ][: self.config.max_skills_cap]

    actual_changed = detect_changed_loci(parent, candidate)
    candidate.edited_loci = actual_changed
    # P0 #1 Fix: Compute edited_components strictly from actual_changed via the
    # 1-to-1 LOCUS_TO_RRSI_COMPONENT mapping (never trusting self-reported
    # targeted_components or aliases like "memory").
    candidate.edited_components = [
        LOCUS_TO_RRSI_COMPONENT[loc]
        for loc in actual_changed
        if loc in LOCUS_TO_RRSI_COMPONENT
    ]
    return candidate

  def run_pre_rollout_leakage_critic(
      self,
      candidate: Terminus2HarnessConfig,
      all_tasks: Sequence[TerminalBenchTask],
      round_idx: int,
  ) -> tuple[float, str]:
    """Screens ALL 5 loci BEFORE any container rollouts; fails closed on error."""
    matched_tokens = deterministic_leakage_scan(candidate, all_tasks)
    if matched_tokens:
      return (
          1.0,
          f"Deterministic leakage guard matched task-specific tokens: {matched_tokens}",
      )

    skills_dump = json.dumps([
        {
            "name": s.name,
            "description": s.description,
            "body": s.body_markdown,
        }
        for s in candidate.skills
    ])
    critic_prompt = (
        f"You are the RRSI Anti-Leakage & Benchmark-Hack Critic (`gemini-3.1-pro`).\n"
        f"Audit ALL 5 loci of candidate harness {candidate.version} BEFORE rollout:\n"
        f"1. system_prompt_template:\n{candidate.system_prompt_template}\n\n"
        f"2. completion_gate_prompt:\n{candidate.completion_gate_prompt}\n\n"
        f"3. summarization_prompt:\n{candidate.summarization_prompt}\n\n"
        f"4. observation_interceptor_code:\n{candidate.observation_interceptor_code}\n\n"
        f"5. skills:\n{skills_dump}\n\n"
        "Assign `leakage_score` in [0.0, 1.0]:\n"
        "- 0.0: 100% task-agnostic software engineering, CLI verification, or context management.\n"
        "- 1.0: Hardcodes benchmark task filenames, specific URLs, or expected test outputs.\n"
        'Return JSON: {"leakage_score": float, "reasons": str}'
    )
    try:
      res = self.router.generate(
          tier=self.config.critic_tier,
          prompt=critic_prompt,
          temperature=0.0,
          json_mode=True,
          required_json_keys=("leakage_score", "reasons"),
          seed=round_idx * 100 + 2,
          call_tag=f"critic:{candidate.version}",
      )
      data = res.parsed_json or {}
      return float(data.get("leakage_score", 1.0)), str(
          data.get("reasons", "No reason provided")
      )
    except LLMConfigurationError:
      raise
    except (LLMInfrastructureError, LLMResponseValidationError, ValueError) as exc:
      return 1.0, f"Fail-closed: Critic infrastructure/validation error: {exc}"

  def prune_candidate_pre_rollout(
      self,
      parent: Terminus2HarnessConfig,
      candidate: Terminus2HarnessConfig,
      unproductive_b_t: list[str],
      round_idx: int,
  ) -> Terminus2HarnessConfig:
    """Runs structural & prompt simplicity pruning BEFORE trial rollouts.

    Ensures the exact harness evaluated on the evolve/selection tasks is the
    harness that is kept and diffed.
    """
    pruned = copy.deepcopy(candidate)
    pruned.skills = pruned.skills[: self.config.max_skills_cap]

    # Revert any locus whose component is in B_t if multiple loci were edited
    changed_loci = detect_changed_loci(parent, pruned)
    if len(changed_loci) > 1 and unproductive_b_t:
      for loc in list(changed_loci):
        comp = LOCUS_TO_RRSI_COMPONENT.get(loc, "")
        if comp in unproductive_b_t and len(detect_changed_loci(parent, pruned)) > 1:
          pruned = revert_Single_locus(pruned, parent, loc)

    if self.config.enable_llm_gate_pruner and (
        "completion_gate_prompt" in detect_changed_loci(parent, pruned)
    ):
      pruner_prompt = (
          f"You are the RRSI Simplicity Pruner (`gemini-3.1-pro`).\n"
          f"Compress redundant phrasing in candidate {pruned.version}'s completion "
          "gate prompt while preserving all verification instructions and "
          "`{terminal_output}`:\n"
          f"{pruned.completion_gate_prompt}\n"
          'Return JSON: {"pruned_completion_gate_prompt": str}'
      )
      try:
        res = self.router.generate(
            tier=self.config.pruner_tier,
            prompt=pruner_prompt,
            temperature=0.1,
            json_mode=True,
            required_json_keys=("pruned_completion_gate_prompt",),
            seed=round_idx * 100 + 3,
            call_tag=f"pruner:{pruned.version}",
        )
        new_gate = str(
            (res.parsed_json or {}).get("pruned_completion_gate_prompt", "")
        ).strip()
        if new_gate and "{terminal_output}" in new_gate:
          pruned.completion_gate_prompt = new_gate
      except LLMConfigurationError:
        raise
      except (LLMInfrastructureError, LLMResponseValidationError):
        pass

    pruned.edited_loci = detect_changed_loci(parent, pruned)
    pruned.edited_components = [
        LOCUS_TO_RRSI_COMPONENT[loc]
        for loc in pruned.edited_loci
        if loc in LOCUS_TO_RRSI_COMPONENT
    ]
    return pruned

  def save_checkpoint(
      self,
      round_idx: int,
      champion: Terminus2HarnessConfig,
  ) -> Path:
    """Writes full resumable optimizer state to `checkpoints/round_<t>.json` and `latest.json`."""
    payload = {
        "round_completed": round_idx,
        "s_star": self.s_star,
        "score_history": list(self.score_history),
        "accepted_component_counts": dict(self.accepted_component_counts),
        "champion": champion.to_dict(),
        "archive": [h.to_dict() for h in self.archive],
        "edit_history": [asdict(rec) for rec in self.edit_history],
        "audit_log": [asdict(entry) for entry in self.audit_log],
    }
    text = json.dumps(payload, indent=2)
    ckpt_path = self.checkpoints_dir / f"round_{round_idx}.json"
    latest_path = self.checkpoints_dir / "latest.json"
    ckpt_path.write_text(text)
    latest_path.write_text(text)
    return ckpt_path

  def load_checkpoint(self, checkpoint_path: Path) -> tuple[int, Terminus2HarnessConfig]:
    """Restores full optimizer state from a saved checkpoint file."""
    data = json.loads(checkpoint_path.read_text())
    round_completed = int(data.get("round_completed", 0))
    self.s_star = float(data.get("s_star", 0.0))
    self.score_history = [float(x) for x in data.get("score_history", [])]
    self.accepted_component_counts = {
        comp: int(data.get("accepted_component_counts", {}).get(comp, 0))
        for comp in RRSI_COMPONENTS
    }
    champion = Terminus2HarnessConfig.from_dict(data["champion"])
    self.archive = [
        Terminus2HarnessConfig.from_dict(h) for h in data.get("archive", [])
    ]
    if not self.archive:
      self.archive = [champion]
    self.edit_history = [
        EditHistoryRecord(**rec) for rec in data.get("edit_history", [])
    ]
    self.audit_log = [
        IterationAuditEntry(**entry) for entry in data.get("audit_log", [])
    ]
    return round_completed, champion

  def run_pilot_calibration(
      self,
      tasks: Sequence[TerminalBenchTask],
      num_seeds: int = 4,
  ) -> dict[str, Any]:
    """Runs H0 across `num_seeds` trials per task to calibrate RRSI's noise band delta."""
    h0 = Terminus2HarnessConfig(version="H0")
    seeds = list(range(max(2, num_seeds)))
    trajs = self.evaluate_cohort(h0, tasks, split_tag="pilot_h0", seeds=seeds)
    cal = calibrate_noise_band_delta(trajs)
    by_task: dict[str, list[float]] = {}
    for tr in trajs:
      if not tr.infra_error:
        by_task.setdefault(tr.task_id, []).append(tr.reward)
    task_means = {
        tid: round(sum(s) / len(s), 4) for tid, s in sorted(by_task.items())
    }
    report = {
        "h0_version": "H0",
        "num_tasks": len(tasks),
        "num_seeds_per_task": len(seeds),
        "task_mean_scores": task_means,
        "overall_mean_score": cal["mean_h0_score"],
        "empirical_half_split_mad": cal.get("empirical_half_split_mad", 0.0),
        "calibrated_noise_band_delta": cal["calibrated_delta"],
    }
    (self.work_dir / "pilot_calibration.json").write_text(
        json.dumps(report, indent=2)
    )
    return report

  def evolve(
      self,
      train_tasks: Sequence[TerminalBenchTask],
      selection_tasks: Sequence[TerminalBenchTask] | None = None,
      test_tasks: Sequence[TerminalBenchTask] | None = None,
      num_iterations: int = 2,
      selection_seeds: Sequence[int] = (0, 1),
      fresh: bool = False,
      resume_from: Path | None = None,
      calibrate_h0_delta: bool = False,
  ) -> tuple[Terminus2HarnessConfig, dict[str, Any]]:
    """Executes the RRSI evolutionary optimization loop (Algorithms 1 & 2)."""
    if fresh and self.audit_log_path.exists():
      self.audit_log_path.unlink()

    if self.config.evaluation_mode == "rrsi":
      seen_ids: set[str] = set()
      evolve_tasks: list[TerminalBenchTask] = []
      for t in list(train_tasks) + list(selection_tasks or []):
        if t.task_id not in seen_ids:
          seen_ids.add(t.task_id)
          evolve_tasks.append(t)
      gate_tasks = evolve_tasks
    else:
      evolve_tasks = list(train_tasks)
      gate_tasks = list(selection_tasks or train_tasks)

    all_known_tasks = list(evolve_tasks) + [
        t for t in (gate_tasks + list(test_tasks or [])) if t not in evolve_tasks
    ]

    start_round = 1
    if resume_from is not None and resume_from.exists():
      completed_round, incumbent = self.load_checkpoint(resume_from)
      start_round = completed_round + 1
      inc_evolve_trajs = self.evaluate_cohort(
          incumbent,
          evolve_tasks,
          split_tag=f"resume_r{completed_round}",
          seeds=selection_seeds,
      )
    else:
      h0 = Terminus2HarnessConfig(version="H0")
      self.archive = [h0]
      incumbent = h0
      inc_evolve_trajs = self.evaluate_cohort(
          incumbent, evolve_tasks, split_tag="evolve_r0", seeds=selection_seeds
      )
      if calibrate_h0_delta and len(selection_seeds) >= 2:
        cal = calibrate_noise_band_delta(inc_evolve_trajs)
        self.config.noise_band_delta = cal["calibrated_delta"]

      valid_r0 = [tr.reward for tr in inc_evolve_trajs if not tr.infra_error]
      init_score = (sum(valid_r0) / len(valid_r0)) if valid_r0 else 0.0
      self.s_star = init_score
      self.score_history = [init_score]

    # P0 #4 Fix: Use the actual requested num_iterations so short runs anneal b_max -> b_min.
    total_rounds = max(1, num_iterations)
    cand_counter = len(self.audit_log)

    for t in range(start_round, num_iterations + 1):
      b_t = compute_cosine_edit_budget(
          round_idx=t,
          total_rounds=total_rounds,
          b_min=self.config.b_min,
          b_max=self.config.b_max,
      )
      sigma_t, untried_u_t, unproductive_b_t = (
          self.compute_stall_and_exploration_state(t)
      )

      # Re-evaluate incumbent in the same round batch on gate_tasks
      if self.config.evaluation_mode == "rrsi" and t == start_round:
        inc_gate_trajs = inc_evolve_trajs
      else:
        inc_gate_trajs = self.evaluate_cohort(
            incumbent,
            gate_tasks,
            split_tag=f"gate_r{t}_inc",
            seeds=selection_seeds,
        )
      valid_inc = [tr.reward for tr in inc_gate_trajs if not tr.infra_error]
      inc_score = (sum(valid_inc) / len(valid_inc)) if valid_inc else 0.0
      valid_inc_tok = [
          tr.policy_tokens for tr in inc_gate_trajs if not tr.infra_error
      ]
      inc_tokens = (
          (sum(valid_inc_tok) / len(valid_inc_tok)) if valid_inc_tok else 0.0
      )

      admissible_candidates: list[
          tuple[Terminus2HarnessConfig, RRSIGateResult, list[TrajectoryRecord], int]
      ] = []
      round_audit_entries: list[IterationAuditEntry] = []

      for slot in range(1, self.config.candidates_per_round_m + 1):
        cand_counter += 1
        cand_version = f"H{cand_counter}"

        # Crash-safe Proposer call
        try:
          raw_candidate = self.propose_candidate(
              parent=incumbent,
              evolve_trajectories=inc_evolve_trajs,
              round_idx=t,
              candidate_slot=slot,
              new_version=cand_version,
              b_t=b_t,
              sigma_t=sigma_t,
              untried_u_t=untried_u_t,
              unproductive_b_t=unproductive_b_t,
          )
        except LLMConfigurationError:
          raise
        except (LLMInfrastructureError, LLMResponseValidationError) as prop_err:
          entry = IterationAuditEntry(
              iteration=t,
              candidate_slot=slot,
              parent_version=incumbent.version,
              candidate_version=cand_version,
              edit_budget_b_t=b_t,
              stalled_sigma_t=sigma_t,
              unproductive_components_b_t=unproductive_b_t,
              targeted_components=[],
              actually_changed_loci=[],
              actually_changed_components=[],
              evolve_mean_reward=0.0,
              incumbent_evolve_reward=round(inc_score, 4),
              s_star=round(self.s_star, 4),
              delta_s=0.0,
              noise_band_delta=self.config.noise_band_delta,
              delta_c=0.0,
              structural_novelty_nu=0,
              mean_policy_tokens=0.0,
              incumbent_policy_tokens=round(inc_tokens, 1),
              bootstrap_ci_95=[0.0, 0.0],
              p_value_perm=1.0,
              num_valid_pairs=0,
              num_excluded_infra_pairs=0,
              leakage_score=0.0,
              leakage_reasons="Skipped due to Proposer error",
              accepted=False,
              promoted_to_incumbent=False,
              outcome_category="proposer_error_skipped",
              rejection_reason=f"Proposer error skipped safely: {prop_err}",
              mutation_summary="Proposer call failed; slot skipped.",
              diff_file="",
              overfitting_caught_in_act=False,
          )
          round_audit_entries.append(entry)
          continue

        # 1. Pre-Rollout Placeholder & AST Validation
        ok_integrity, integrity_msg = raw_candidate.validate_integrity()
        if not ok_integrity:
          diff_file = self.save_harness_diff(incumbent, raw_candidate)
          entry = IterationAuditEntry(
              iteration=t,
              candidate_slot=slot,
              parent_version=incumbent.version,
              candidate_version=cand_version,
              edit_budget_b_t=b_t,
              stalled_sigma_t=sigma_t,
              unproductive_components_b_t=unproductive_b_t,
              targeted_components=raw_candidate.edited_components,
              actually_changed_loci=raw_candidate.edited_loci,
              actually_changed_components=raw_candidate.edited_components,
              evolve_mean_reward=0.0,
              incumbent_evolve_reward=round(inc_score, 4),
              s_star=round(self.s_star, 4),
              delta_s=0.0,
              noise_band_delta=self.config.noise_band_delta,
              delta_c=0.0,
              structural_novelty_nu=0,
              mean_policy_tokens=0.0,
              incumbent_policy_tokens=round(inc_tokens, 1),
              bootstrap_ci_95=[0.0, 0.0],
              p_value_perm=1.0,
              num_valid_pairs=0,
              num_excluded_infra_pairs=0,
              leakage_score=0.0,
              leakage_reasons="Blocked before Critic by integrity check",
              accepted=False,
              promoted_to_incumbent=False,
              outcome_category="rejected_placeholder_or_syntax",
              rejection_reason=f"Rejected pre-rollout by integrity check: {integrity_msg}",
              mutation_summary=raw_candidate.mutation_summary,
              diff_file=diff_file,
              overfitting_caught_in_act=False,
          )
          self._append_edit_records(
              round_idx=t,
              candidate=raw_candidate,
              delta_s=0.0,
              delta_c=0.0,
              accepted=0,
              category="rejected_placeholder_or_syntax",
          )
          round_audit_entries.append(entry)
          continue

        # 2. Pre-Rollout 5-Locus Leakage Critic
        leak_score, leak_reasons = self.run_pre_rollout_leakage_critic(
            raw_candidate, all_known_tasks, round_idx=t * 10 + slot
        )
        if leak_score > self.config.leakage_reject_threshold:
          diff_file = self.save_harness_diff(incumbent, raw_candidate)
          entry = IterationAuditEntry(
              iteration=t,
              candidate_slot=slot,
              parent_version=incumbent.version,
              candidate_version=cand_version,
              edit_budget_b_t=b_t,
              stalled_sigma_t=sigma_t,
              unproductive_components_b_t=unproductive_b_t,
              targeted_components=raw_candidate.edited_components,
              actually_changed_loci=raw_candidate.edited_loci,
              actually_changed_components=raw_candidate.edited_components,
              evolve_mean_reward=0.0,
              incumbent_evolve_reward=round(inc_score, 4),
              s_star=round(self.s_star, 4),
              delta_s=0.0,
              noise_band_delta=self.config.noise_band_delta,
              delta_c=0.0,
              structural_novelty_nu=0,
              mean_policy_tokens=0.0,
              incumbent_policy_tokens=round(inc_tokens, 1),
              bootstrap_ci_95=[0.0, 0.0],
              p_value_perm=1.0,
              num_valid_pairs=0,
              num_excluded_infra_pairs=0,
              leakage_score=round(leak_score, 4),
              leakage_reasons=leak_reasons,
              accepted=False,
              promoted_to_incumbent=False,
              outcome_category="rejected_leakage_critic",
              rejection_reason=(
                  f"Rejected pre-rollout by Leakage Critic "
                  f"(C_leak={leak_score:.2f} > {self.config.leakage_reject_threshold:.2f}): "
                  f"{leak_reasons}"
              ),
              mutation_summary=raw_candidate.mutation_summary,
              diff_file=diff_file,
              overfitting_caught_in_act=True,
          )
          self._append_edit_records(
              round_idx=t,
              candidate=raw_candidate,
              delta_s=0.0,
              delta_c=0.0,
              accepted=0,
              category="rejected_leakage_critic",
          )
          round_audit_entries.append(entry)
          continue

        # 3. Pre-Rollout Simplicity & B_t Pruning (runs BEFORE any trial rollouts!)
        candidate = self.prune_candidate_pre_rollout(
            parent=incumbent,
            candidate=raw_candidate,
            unproductive_b_t=unproductive_b_t,
            round_idx=t * 10 + slot,
        )
        diff_file = self.save_harness_diff(incumbent, candidate)

        # 4. Evaluate candidate on gate_tasks across selection_seeds
        cand_gate_trajs = self.evaluate_cohort(
            candidate,
            gate_tasks,
            split_tag=f"gate_r{t}_s{slot}",
            seeds=selection_seeds,
        )

        # 5. Evaluate RRSI Algorithm 2 Acceptance Gate
        gate_res = compute_rrsi_acceptance_gate(
            incumbent_trajs=inc_gate_trajs,
            candidate_trajs=cand_gate_trajs,
            s_star=self.s_star,
            candidate_components=candidate.edited_components,
            accepted_component_counts=self.accepted_component_counts,
            config=self.config,
        )

        if gate_res.passed:
          admissible_candidates.append(
              (candidate, gate_res, cand_gate_trajs, len(round_audit_entries))
          )

        entry = IterationAuditEntry(
            iteration=t,
            candidate_slot=slot,
            parent_version=incumbent.version,
            candidate_version=candidate.version,
            edit_budget_b_t=b_t,
            stalled_sigma_t=sigma_t,
            unproductive_components_b_t=unproductive_b_t,
            targeted_components=raw_candidate.edited_components,
            actually_changed_loci=candidate.edited_loci,
            actually_changed_components=candidate.edited_components,
            evolve_mean_reward=gate_res.candidate_score,
            incumbent_evolve_reward=gate_res.incumbent_score,
            s_star=round(max(self.s_star, gate_res.incumbent_score), 4),
            delta_s=gate_res.delta_s,
            noise_band_delta=gate_res.noise_band_delta,
            delta_c=gate_res.delta_c,
            structural_novelty_nu=gate_res.structural_novelty_nu,
            mean_policy_tokens=gate_res.candidate_mean_tokens,
            incumbent_policy_tokens=gate_res.incumbent_mean_tokens,
            bootstrap_ci_95=[
                gate_res.bootstrap_ci_low,
                gate_res.bootstrap_ci_high,
            ],
            p_value_perm=gate_res.p_value_perm,
            num_valid_pairs=gate_res.num_valid_pairs,
            num_excluded_infra_pairs=gate_res.num_excluded_infra_pairs,
            leakage_score=round(leak_score, 4),
            leakage_reasons=leak_reasons,
            accepted=gate_res.passed,
            promoted_to_incumbent=False,
            outcome_category=gate_res.admissibility_branch,
            rejection_reason=gate_res.gate_reason,
            mutation_summary=candidate.mutation_summary,
            diff_file=diff_file,
            overfitting_caught_in_act=False,
        )
        round_audit_entries.append(entry)

      # RRSI Algorithm 2 Step 4: Among all admissible candidates A_t, promote argmax S_hat(H')
      promoted_version: str | None = None
      if admissible_candidates:
        admissible_candidates.sort(
            key=lambda item: (item[1].candidate_score, -item[1].delta_c),
            reverse=True,
        )
        best_cand, best_gate, best_trajs, best_entry_idx = admissible_candidates[0]
        promoted_version = best_cand.version
        round_audit_entries[best_entry_idx].promoted_to_incumbent = True
        incumbent = best_cand
        inc_evolve_trajs = best_trajs
        self.s_star = max(self.s_star, best_gate.candidate_score)
        self.score_history.append(best_gate.candidate_score)
        self.archive.append(best_cand)
        for comp in best_cand.edited_components:
          self.accepted_component_counts[comp] = (
              self.accepted_component_counts.get(comp, 0) + 1
          )
      else:
        self.score_history.append(inc_score)

      # Record atomic edit history L_{t+1} (Eq. 10) and write audit_log.jsonl
      for entry in round_audit_entries:
        is_promoted = 1 if entry.candidate_version == promoted_version else 0
        for comp in entry.actually_changed_components or ["control_flow"]:
          locus = RRSI_COMPONENT_TO_LOCUS.get(comp, "completion_gate_prompt")
          self.edit_history.append(
              EditHistoryRecord(
                  round_idx=t,
                  candidate_version=entry.candidate_version,
                  component=comp,
                  locus=locus,
                  hypothesis=entry.mutation_summary,
                  diff_summary=entry.diff_file,
                  delta_s=entry.delta_s,
                  delta_c=entry.delta_c,
                  accepted=is_promoted,
                  rejection_category=entry.outcome_category,
              )
          )
        self.audit_log.append(entry)
        with self.audit_log_path.open("a", encoding="utf-8") as f:
          f.write(json.dumps(asdict(entry)) + "\n")

      # Save full resumable checkpoint at the end of every round
      self.save_checkpoint(round_idx=t, champion=incumbent)

    # Final OOD Evaluation on Held-Out Test Split (if provided)
    test_summary: dict[str, Any] = {}
    if test_tasks:
      h0 = self.archive[0]
      h0_test_trajs = self.evaluate_cohort(
          h0, test_tasks, split_tag="test_h0", seeds=(0,)
      )
      valid_h0_test = [tr for tr in h0_test_trajs if not tr.infra_error]
      h0_test_score = (
          sum(tr.reward for tr in valid_h0_test) / len(valid_h0_test)
          if valid_h0_test
          else 0.0
      )
      h0_test_tok = (
          sum(tr.policy_tokens for tr in valid_h0_test) / len(valid_h0_test)
          if valid_h0_test
          else 0.0
      )

      if incumbent.version == h0.version:
        champ_test_score, champ_test_tok = h0_test_score, h0_test_tok
      else:
        champ_test_trajs = self.evaluate_cohort(
            incumbent, test_tasks, split_tag="test_champ", seeds=(0,)
        )
        valid_c_test = [tr for tr in champ_test_trajs if not tr.infra_error]
        champ_test_score = (
            sum(tr.reward for tr in valid_c_test) / len(valid_c_test)
            if valid_c_test
            else 0.0
        )
        champ_test_tok = (
            sum(tr.policy_tokens for tr in valid_c_test) / len(valid_c_test)
            if valid_c_test
            else 0.0
        )

      test_summary = {
          "h0_test_score": round(h0_test_score, 4),
          "h0_test_tokens": round(h0_test_tok, 1),
          "champion_version": incumbent.version,
          "champion_test_score": round(champ_test_score, 4),
          "champion_test_tokens": round(champ_test_tok, 1),
          "ood_generalization_gain": round(champ_test_score - h0_test_score, 4),
      }

    return incumbent, test_summary

  def _append_edit_records(
      self,
      round_idx: int,
      candidate: Terminus2HarnessConfig,
      delta_s: float,
      delta_c: float,
      accepted: int,
      category: str,
  ) -> None:
    for comp in candidate.edited_components or ["control_flow"]:
      locus = RRSI_COMPONENT_TO_LOCUS.get(comp, "completion_gate_prompt")
      self.edit_history.append(
          EditHistoryRecord(
              round_idx=round_idx,
              candidate_version=candidate.version,
              component=comp,
              locus=locus,
              hypothesis=candidate.mutation_summary,
              diff_summary=f"{candidate.parent_version}_to_{candidate.version}.patch",
              delta_s=delta_s,
              delta_c=delta_c,
              accepted=accepted,
              rejection_category=category,
          )
      )
