"""Harness-Agnostic RRSI (arXiv:2609.24972) + AIDE^2 (arXiv:2609.26457) Engine.

Zero Harness-Specific Imports:
- Operates strictly through the `AgentHarness` contract (`contracts.py`),
  `TrialExecutor` (`sandbox.py`), `GeminiTieredRouter` (`llm_client.py`), and
  `TaskSpec` (`task_loader.py`).
- Any agent harness (`Terminus-2` today, or any future harness implementing
  `AgentHarness`) plugs directly into this optimizer without modifying a single
  line of `rrsi_exp`.

RRSI Workflow Owned by `rrsi_exp`:
1. Sequential 1-by-1 task execution (`max_parallel_trials=1` by default) with
   mid-task standby API key failover and `trajectory.json` disk-cache recovery.
2. Post-rollout test verification (`verify.sh`) and failure-log extraction.
3. Proposer (`argon`) conditioned on post-rollout failure logs, full parent
   editable state, historical edit ledger `L_t` (Eq. 10), cosine atomic edit
   budget `b_t` (Eq. 4 & 9), stall exploration `U_t` (Eq. 13), and unproductive
   pruning set `B_t` (Eq. 14).
4. Pre-rollout Integrity Validator + 5-locus Leakage Critic (`pro`) +
   Simplicity Pruner (`pro`).
5. RRSI Algorithm 2 Noise-Band Acceptance Gate (Eq. 5, 7, 15–17) + paired
   bootstrap 95% CI & sign-flip permutation diagnostics.
6. Separate per-round & per-champion `editable/` state directories maintained
   on disk (`editable_states/`, `rounds/round_XX/slot_Y_HZ/editable/`,
   `champion_editable/`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import shutil
import time
from typing import Any, Literal, Sequence

from rrsi_exp.contracts import (
    AgentHarness,
    HarnessEditableState,
    LLMConfigurationError,
    LLMInfrastructureError,
    LLMResponseValidationError,
    RRSI_COMPONENTS,
    RRSI_STRUCTURAL_COMPONENTS,
    TrajectoryRecord,
    load_trajectory_record,
    save_trajectory_record,
)
from rrsi_exp.llm_client import GeminiTieredRouter, ModelTier
from rrsi_exp.sandbox import TrialExecutor
from rrsi_exp.task_loader import TaskSpec


@dataclass
class RRSIRegularizationConfig:
  """Hyperparameters from RRSI Table 5 (Coding Domain, p. 22) + execution controls."""

  # Schedule & evaluation budget (Table 5: T=20, k=2, b_min=1, b_max=4)
  total_rounds: int = 20
  trials_per_task_k: int = 2
  b_max: int = 4
  b_min: int = 1
  candidates_per_round_m: int = 2
  exploratory_slots_m_draft: int = 1

  # Noise band & stall/pruning windows (Table 5: delta=0.017 at 178 trials;
  # calibrate via 2k-seed `--mode pilot` at smaller cohort sizes!)
  noise_band_delta: float = 0.017
  delta_null_quantile: float = 0.90
  stall_window_w: int = 3
  prune_window_n: int = 4

  # Cost-control & within-band admissibility (beta_0=0.10; beta_1=None auto-scales
  # to `0.25 * N_trials`, e.g., 5.0 at 20 trials and 44.5 at 178 trials)
  cost_base_allowance_beta0: float = 0.10
  cost_gain_slope_beta1: float | None = None
  within_band_score_weight_ws: float = 0.0
  within_band_cost_weight_wc: float = 1.0
  within_band_novelty_weight_wn: float = 0.10

  # Guardrails & sequential execution defaults (1-by-1 task execution by default!)
  max_turns_per_trial: int = 60
  max_input_tokens: int = 2_000_000
  max_output_tokens: int = 500_000
  max_trial_tokens: int = 2_500_000
  max_skills_cap: int = 5
  leakage_reject_threshold: float = 0.20
  max_infra_error_rate: float = 0.20
  max_parallel_trials: int = 1
  reuse_cached_trials: bool = True
  per_task_infra_retries: int = 1
  infra_retry_cooldown_sec: float = 1.5
  verbose_progress: bool = False
  enable_llm_simplicity_pruner: bool = False
  enable_trajectory_analyst: bool = True
  hide_scores_from_proposer: bool = False
  evaluation_mode: Literal["rrsi", "hybrid_three_split"] = "rrsi"
  proposer_tier: ModelTier = "proposer"
  analyst_tier: ModelTier = "critic"
  critic_tier: ModelTier = "critic"
  pruner_tier: ModelTier = "critic"


def resolve_cost_gain_slope_beta1(
    config: RRSIRegularizationConfig, n_trials: int
) -> float:
  """Resolves `beta_1` (`0.25 * N_trials` when `cost_gain_slope_beta1` is `None`)."""
  if config.cost_gain_slope_beta1 is not None:
    return float(config.cost_gain_slope_beta1)
  return round(0.25 * max(1, int(n_trials)), 4)


def _trial_total_tokens(tr: TrajectoryRecord) -> int:
  """Returns total tokens billed for a trial (`policy_tokens + subagent_tokens`)."""
  tot = int(tr.total_tokens or 0)
  if tot > 0:
    return tot
  return int((tr.policy_tokens or 0) + (tr.subagent_tokens or 0))


@dataclass
class EditHistoryRecord:
  """Single measured atomic edit entry in RRSI's historical ledger L_t (Eq. 10)."""

  round_idx: int
  candidate_version: str
  component: str
  locus: str
  hypothesis: str
  diff_summary: str
  delta_s: float
  delta_c: float
  accepted: int
  rejection_category: str = "accepted"
  measured: bool = True


@dataclass
class RRSIGateResult:
  """Result of RRSI Algorithm 2 acceptance evaluation + Appendix E.2 diagnostics."""

  passed: bool
  admissibility_branch: str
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
  editable_state_dir: str
  overfitting_caught_in_act: bool


def compute_cosine_edit_budget(
    round_idx: int,
    total_rounds: int = 20,
    b_min: int = 1,
    b_max: int = 4,
) -> int:
  """RRSI Eq. 4 & Eq. 9 cosine-annealed atomic edit budget b_t."""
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
  """RRSI Appendix E.2: 10,000-resample paired task-level bootstrap CI."""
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
    eval_seeds_k: int = 2,
    quantile: float = 0.90,
    n_splits: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
  """Calibrates RRSI's noise band `delta` from a `2k`-seed pilot (`--mode pilot`).

  Draws disjoint `k`-seed H0 halves (`S_A`, `S_B`) per task, computes the empirical
  `quantile` (default 90th percentile) of the one-sided null `Delta S = S_B - S_A`,
  and enforces a hard floor of `2 / N_trials` (`N_trials = num_tasks * k`).
  """
  by_task: dict[str, list[float]] = {}
  for tr in h0_trajectories:
    if tr.infra_error:
      continue
    by_task.setdefault(tr.task_id, []).append(float(tr.reward))

  k = max(1, int(eval_seeds_k))
  min_pilot_seeds = 2 * k
  tasks_with_2k = {
      tid: scores
      for tid, scores in by_task.items()
      if len(scores) >= min_pilot_seeds
  }
  sufficient_pilot_seeds = (
      len(tasks_with_2k) > 0 and len(tasks_with_2k) == len(by_task)
  )

  if tasks_with_2k:
    valid_tasks = tasks_with_2k
    half_size = k
  else:
    valid_tasks = {
        tid: scores for tid, scores in by_task.items() if len(scores) >= 2
    }
    half_size = (
        max(1, min(len(s) // 2 for s in valid_tasks.values()))
        if valid_tasks
        else 1
    )

  n_trials_eval = max(1, (len(valid_tasks) or max(1, len(by_task))) * k)
  min_floor = 2.0 / n_trials_eval
  mixed_tasks = [
      tid
      for tid, scores in sorted(by_task.items())
      if scores and 0.0 < (sum(scores) / len(scores)) < 1.0
  ]

  if not valid_tasks:
    return {
        "calibrated_delta": round(max(0.017, min_floor), 4),
        "delta_null_quantile": round(float(quantile), 4),
        "empirical_null_quantile": 0.0,
        "empirical_null_q95": 0.0,
        "empirical_half_split_mad": 0.0,
        "delta_floor_2_over_n_trials": round(min_floor, 4),
        "eval_seeds_k": k,
        "n_trials_eval": n_trials_eval,
        "recommended_beta1": round(0.25 * n_trials_eval, 4),
        "sufficient_pilot_seeds": False,
        "num_tasks": len(by_task),
        "mean_h0_score": 0.0,
        "mixed_variance_tasks": mixed_tasks,
        "num_mixed_variance_tasks": len(mixed_tasks),
        "note": (
            f"Insufficient repeated trials per task (<2; need >={min_pilot_seeds} "
            f"for a 2k-seed pilot); applying floor max(0.017, 2/N_trials)."
        ),
    }

  rng = random.Random(seed)
  signed_null_diffs: list[float] = []
  abs_diffs: list[float] = []
  for _ in range(max(1, int(n_splits))):
    half_a_task_means: list[float] = []
    half_b_task_means: list[float] = []
    for _, scores in sorted(valid_tasks.items()):
      shuffled = list(scores)
      rng.shuffle(shuffled)
      half_a = shuffled[:half_size]
      half_b = shuffled[half_size : 2 * half_size]
      half_a_task_means.append(sum(half_a) / len(half_a))
      half_b_task_means.append(sum(half_b) / len(half_b))
    s_a = sum(half_a_task_means) / len(half_a_task_means)
    s_b = sum(half_b_task_means) / len(half_b_task_means)
    signed_null_diffs.append(s_b - s_a)
    signed_null_diffs.append(s_a - s_b)
    abs_diffs.append(abs(s_b - s_a))

  signed_null_diffs.sort()
  q = max(0.5, min(0.999, float(quantile)))
  q_idx = min(
      len(signed_null_diffs) - 1,
      max(0, int(math.ceil(q * len(signed_null_diffs))) - 1),
  )
  q95_idx = min(
      len(signed_null_diffs) - 1,
      max(0, int(math.ceil(0.95 * len(signed_null_diffs))) - 1),
  )
  null_q = max(0.0, signed_null_diffs[q_idx])
  null_q95 = max(0.0, signed_null_diffs[q95_idx])
  mean_abs_diff = sum(abs_diffs) / len(abs_diffs)
  mean_h0 = sum(
      sum(scores) / len(scores) for scores in valid_tasks.values()
  ) / len(valid_tasks)
  calibrated_delta = round(max(null_q, min_floor), 4)
  return {
      "calibrated_delta": calibrated_delta,
      "delta_null_quantile": round(q, 4),
      "empirical_null_quantile": round(null_q, 4),
      "empirical_null_q95": round(null_q95, 4),
      "empirical_half_split_mad": round(mean_abs_diff, 4),
      "delta_floor_2_over_n_trials": round(min_floor, 4),
      "eval_seeds_k": k,
      "n_trials_eval": n_trials_eval,
      "recommended_beta1": round(0.25 * n_trials_eval, 4),
      "sufficient_pilot_seeds": sufficient_pilot_seeds,
      "num_tasks": len(valid_tasks),
      "mean_h0_score": round(mean_h0, 4),
      "mixed_variance_tasks": mixed_tasks,
      "num_mixed_variance_tasks": len(mixed_tasks),
  }


def compute_rrsi_acceptance_gate(
    incumbent_trajs: Sequence[TrajectoryRecord],
    candidate_trajs: Sequence[TrajectoryRecord],
    s_star: float,
    candidate_components: Sequence[str],
    accepted_component_counts: dict[str, int],
    config: RRSIRegularizationConfig,
) -> RRSIGateResult:
  """RRSI Algorithm 2 (Eq. 5, 7, 15-17) with paired `(task_id, seed)` infra-error exclusion."""
  inc_by_pair = {(tr.task_id, tr.seed): tr for tr in incumbent_trajs}
  cand_by_pair = {(tr.task_id, tr.seed): tr for tr in candidate_trajs}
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
    i_tok = sum(_trial_total_tokens(t) for t in i_trs) / len(i_trs)
    c_tok = sum(_trial_total_tokens(t) for t in c_trs) / len(c_trs)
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

  cand_comp_set = set(candidate_components)
  structural_novelty_nu = sum(
      1
      for comp in RRSI_STRUCTURAL_COMPONENTS
      if comp in cand_comp_set and accepted_component_counts.get(comp, 0) == 0
  )

  diffs_list = [cand_task_scores[i] - inc_task_scores[i] for i in range(m)]
  ci_low, ci_high = compute_paired_bootstrap_ci(diffs_list)
  p_perm = _exact_sign_flip_permutation_p_value(diffs_list)

  delta = config.noise_band_delta
  effective_s_star = max(s_star, inc_score)
  passes_floor = cand_score >= (effective_s_star - delta - 1e-9)

  effective_beta1 = resolve_cost_gain_slope_beta1(config, valid_pairs)
  allowed_delta_c = (
      config.cost_base_allowance_beta0
      + effective_beta1 * max(0.0, delta_s)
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
          f"and delta_C={delta_c:+.3f} <= {allowed_delta_c:+.3f} (beta_1={effective_beta1:.2f})."
      )
    else:
      passed = False
      branch = "rejected_cost_growth"
      reason = (
          f"Cleared noise band (delta_S=+{delta_s:.3f} > {delta:.3f}) but exceeded "
          f"cost allowance (Eq. 7): delta_C={delta_c:+.3f} > {allowed_delta_c:+.3f} "
          f"(beta_1={effective_beta1:.2f})."
      )
  else:
    if delta_s < -1e-9:
      passed = False
      branch = "rejected_within_noise_band"
      reason = (
          f"Rejected within noise band (Eq. 17, non-degradation guard): "
          f"delta_S={delta_s:+.3f} < 0 (within-band admission requires delta_S >= 0; "
          f"delta={delta:.3f}, delta_C={delta_c:+.3f}, nu_t={structural_novelty_nu})."
      )
    elif within_band_utility > 1e-9:
      passed = True
      branch = "within_noise_band"
      reason = (
          f"Accepted within noise band (Eq. 17): delta_S={delta_s:+.3f} in [0, delta], "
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


GENERIC_LEAK_STOPWORDS: frozenset[str] = frozenset({
    "sqlite",
    "sqlite3",
    "program.py",
    "answer.txt",
    "regex.txt",
    "recover.json",
    "recovered.json",
    "summary.csv",
    "summary.json",
    "secret.txt",
    "cancel.txt",
    "vim.txt",
    "input.tex",
    "main.log",
    "main.tex",
    "dataset.pt",
    "model.pt",
    "weights.pt",
    "access.log",
    "config.json",
    "output.txt",
    "output.json",
})


def _is_meaningful_leak_token(tok_clean: str) -> bool:
  if len(tok_clean) < 3 or tok_clean in GENERIC_LEAK_STOPWORDS:
    return False
  if "/" in tok_clean or "-" in tok_clean or "_" in tok_clean:
    return True
  if "." in tok_clean:
    return len(tok_clean) >= 6
  return len(tok_clean) >= 8


def deterministic_leakage_scan(
    harness: AgentHarness,
    editable_dir: Path,
    all_tasks: Sequence[TaskSpec],
) -> list[str]:
  """Boundary-aware case-insensitive leakage scanner across `editable_dir`."""
  files_map = harness.collect_editable_files_text(editable_dir)
  full_blob = "\n".join(files_map.values()).lower()

  forbidden_tokens: set[str] = set()
  for task in all_tasks:
    tid_clean = task.task_id.strip().lower()
    if len(tid_clean) >= 3 and tid_clean not in GENERIC_LEAK_STOPWORDS:
      forbidden_tokens.add(tid_clean)
    for tok in task.leak_tokens:
      tok_clean = tok.strip().lower()
      if _is_meaningful_leak_token(tok_clean):
        forbidden_tokens.add(tok_clean)

  matched: list[str] = []
  for tok in sorted(forbidden_tokens):
    pattern = rf"(?<![a-z0-9_]){re.escape(tok)}(?![a-z0-9_])"
    if re.search(pattern, full_blob) is not None:
      matched.append(tok)
  return matched


class RRSIHarnessOptimizer:
  """Harness-agnostic RRSI + AIDE^2 evolutionary optimizer."""

  def __init__(
      self,
      harness: AgentHarness,
      router: GeminiTieredRouter,
      executor: TrialExecutor,
      config: RRSIRegularizationConfig | None = None,
      work_dir: Path | None = None,
  ):
    self.harness = harness
    self.router = router
    self.executor = executor
    self.config = config or RRSIRegularizationConfig()
    self.work_dir = (work_dir or Path.cwd()).resolve()

    self.runs_dir = self.work_dir / "runs"
    self.rounds_dir = self.work_dir / "rounds"
    self.diffs_dir = self.work_dir / "diffs"
    self.checkpoints_dir = self.work_dir / "checkpoints"
    self.states_archive_dir = self.work_dir / "editable_states"
    self.base_editable_dir = self.work_dir / "base_editable"
    self.champion_editable_dir = self.work_dir / "champion_editable"
    self.audit_log_path = self.work_dir / "audit_log.jsonl"
    self.meta_calls_path = self.work_dir / "meta_llm_calls.jsonl"
    self.router.meta_log_path = self.meta_calls_path

    for d in (
        self.work_dir,
        self.runs_dir,
        self.rounds_dir,
        self.diffs_dir,
        self.checkpoints_dir,
        self.states_archive_dir,
    ):
      d.mkdir(parents=True, exist_ok=True)
    self.executor.allowed_runs_root = self.runs_dir
    if self.config.max_parallel_trials > 1 and len(self.router.key_pool) > 1:
      self.router.key_pool.configure_worker_shards(
          self.config.max_parallel_trials
      )

    self.archive: list[HarnessEditableState] = []
    self.audit_log: list[IterationAuditEntry] = []
    self.edit_history: list[EditHistoryRecord] = []
    self.accepted_component_counts: dict[str, int] = {
        comp: 0 for comp in RRSI_COMPONENTS
    }
    self.score_history: list[float] = []
    self.s_star: float = 0.0
    self.analyst_cache: dict[str, dict[str, Any]] = {}
    self.pilot_calibration_meta: dict[str, Any] = {}

  def _component_to_locus_map(self) -> dict[str, str]:
    return {
        spec.rrsi_component: spec.locus_id
        for spec in self.harness.editable_components()
    }

  def compute_stall_and_exploration_state(
      self, round_idx: int
  ) -> tuple[int, list[str], list[str]]:
    """Computes stall indicator sigma_t (Eq. 13), untried U_t, and unproductive B_t (Eq. 14)."""
    sigma_t = 0
    if len(self.score_history) >= 2:
      current_s = self.score_history[-1]
      lookback_idx = max(
          0, len(self.score_history) - 1 - self.config.stall_window_w
      )
      past_s = self.score_history[lookback_idx]
      if (current_s - past_s) <= self.config.noise_band_delta + 1e-9:
        sigma_t = 1

    available_components = [
        spec.rrsi_component for spec in self.harness.editable_components()
    ]
    measured_history = [rec for rec in self.edit_history if rec.measured]
    tried_components = {rec.component for rec in measured_history}
    untried_u_t = [c for c in available_components if c not in tried_components]

    unproductive_b_t: list[str] = []
    for comp in sorted(tried_components):
      recent_gains = [
          rec.delta_s
          for rec in measured_history
          if rec.component == comp
          and (round_idx - rec.round_idx) <= self.config.prune_window_n
      ]
      if recent_gains and max(recent_gains) <= 0.0:
        unproductive_b_t.append(comp)

    return sigma_t, untried_u_t, unproductive_b_t

  def compute_trial_cache_fingerprint(
      self, state: HarnessEditableState
  ) -> str:
    """Computes a content-addressed SHA-256 fingerprint for safe `trajectory.json` cache reuse."""
    payload = {
        "harness_name": self.harness.name,
        "harness_code_hash": self.harness.compute_package_code_hash(),
        "editable_files_hash": self.harness.compute_editable_state_hash(
            state.editable_dir
        ),
        # Keep JSON dict keys stable so H0..H5 SHA-256 trial cache fingerprints remain identical
        "flash_model": self.router.resolve_model("rollout"),
        "flash_thinking_budget": self.router.resolve_thinking_budget("rollout"),
        "max_turns": int(self.config.max_turns_per_trial),
        "max_input_tokens": int(self.config.max_input_tokens),
        "max_output_tokens": int(self.config.max_output_tokens),
        "max_trial_tokens": int(self.config.max_trial_tokens),
    }
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]

  def save_state_diff(
      self,
      parent_state: HarnessEditableState,
      candidate_state: HarnessEditableState,
      extra_dest: Path | None = None,
  ) -> str:
    diff_text = self.harness.diff_editable_states(parent_state, candidate_state)
    diff_filename = f"{parent_state.version}_to_{candidate_state.version}.patch"
    (self.diffs_dir / diff_filename).write_text(diff_text, encoding="utf-8")
    if extra_dest is not None:
      extra_dest.parent.mkdir(parents=True, exist_ok=True)
      extra_dest.write_text(diff_text, encoding="utf-8")
    return diff_filename

  def _run_single_trial_safe(
      self,
      state: HarnessEditableState,
      task: TaskSpec,
      ws: Path,
      seed: int,
      cache_fingerprint: str = "",
  ) -> TrajectoryRecord:
    try:
      return self.executor.run_trial(
          state=state,
          task=task,
          trial_run_dir=ws,
          seed=seed,
          max_turns=self.config.max_turns_per_trial,
          max_trial_tokens=self.config.max_trial_tokens,
          max_input_tokens=self.config.max_input_tokens,
          max_output_tokens=self.config.max_output_tokens,
          cache_fingerprint=cache_fingerprint,
      )
    except LLMConfigurationError:
      raise
    except Exception as exc:
      ws.mkdir(parents=True, exist_ok=True)
      err_msg = f"Unhandled trial exception ({type(exc).__name__}): {exc}"
      meta = state.to_metadata_dict()
      if cache_fingerprint:
        meta["cache_fingerprint"] = cache_fingerprint
      fallback = TrajectoryRecord(
          task_id=task.task_id,
          harness_version=state.version,
          seed=seed,
          passed=False,
          reward=0.0,
          verification_message=f"INFRA_ERROR: {err_msg}",
          total_turns=0,
          policy_tokens=0,
          subagent_tokens=0,
          total_tokens=0,
          steps=[],
          infra_error=True,
          infra_error_message=err_msg,
          editable_state_meta=meta,
      )
      save_trajectory_record(fallback, ws / "trajectory.json")
      return fallback

  def evaluate_cohort(
      self,
      state: HarnessEditableState,
      tasks: Sequence[TaskSpec],
      split_tag: str,
      seeds: Sequence[int] = (0,),
  ) -> list[TrajectoryRecord]:
    """Evaluates `state` across `tasks x seeds` (1-by-1 by default) with content-hashed cache recovery."""
    if not tasks:
      return []

    results_by_key: dict[tuple[str, int], TrajectoryRecord] = {}
    pending_jobs: list[tuple[TaskSpec, int, Path]] = []
    cached_hits = 0
    expected_fp = self.compute_trial_cache_fingerprint(state)

    cohort_runs_dir = self.runs_dir / f"{split_tag}_{state.version}"
    for task in tasks:
      for s in seeds:
        ws = cohort_runs_dir / f"{task.task_id}_s{s}"
        traj_file = ws / "trajectory.json"
        if self.config.reuse_cached_trials and traj_file.exists():
          cached = load_trajectory_record(traj_file)
          cached_fp = (
              cached.editable_state_meta.get("cache_fingerprint", "")
              if cached is not None
              else ""
          )
          if (
              cached is not None
              and cached.status == "completed"
              and cached.harness_version == state.version
              and cached.task_id == task.task_id
              and cached.seed == int(s)
              and not cached.infra_error
              and cached_fp == expected_fp
          ):
            results_by_key[(task.task_id, int(s))] = cached
            cached_hits += 1
            continue
        pending_jobs.append((task, int(s), ws))

    if self.config.verbose_progress and cached_hits > 0:
      print(
          f"  [Cache Recovery | {split_tag} | {state.version}] "
          f"Reused {cached_hits}/{cached_hits + len(pending_jobs)} completed trials from disk."
      )

    max_attempts = 1 + max(0, int(self.config.per_task_infra_retries))
    jobs_to_run = list(pending_jobs)

    for attempt_idx in range(max_attempts):
      if not jobs_to_run:
        break
      if attempt_idx > 0:
        if self.config.verbose_progress:
          print(
              f"  [Task Recovery | {split_tag} | {state.version}] "
              f"Retrying {len(jobs_to_run)} transient infra_error trial(s) "
              f"(retry {attempt_idx}/{max_attempts - 1})..."
          )
        if self.config.infra_retry_cooldown_sec > 0:
          time.sleep(self.config.infra_retry_cooldown_sec)
        for _, _, ws in jobs_to_run:
          if ws.exists():
            shutil.rmtree(ws, ignore_errors=True)

      batch_records: list[TrajectoryRecord] = []
      max_workers = max(
          1, min(self.config.max_parallel_trials, len(jobs_to_run))
      )
      if (
          self.config.max_parallel_trials > 1
          and len(self.router.key_pool) > 1
          and not self.router.key_pool.worker_shards_summary()
      ):
        self.router.key_pool.configure_worker_shards(
            self.config.max_parallel_trials
        )
      if max_workers == 1:
        # Default sequential 1-by-1 task execution!
        for idx_job, (task, s, ws) in enumerate(jobs_to_run, start=1):
          rec = self._run_single_trial_safe(
              state, task, ws, s, cache_fingerprint=expected_fp
          )
          batch_records.append(rec)
          if self.config.verbose_progress:
            status_lbl = (
                "INFRA_ERR"
                if rec.infra_error
                else ("PASS" if rec.passed else "FAIL")
            )
            print(
                f"    [{split_tag} | {state.version}] ({idx_job}/{len(jobs_to_run)}) "
                f"{rec.task_id} (seed={rec.seed}): {status_lbl} | turns={rec.total_turns} "
                f"| tokens={_trial_total_tokens(rec)}"
            )
      else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
          fut_map = {
              pool.submit(
                  self._run_single_trial_safe,
                  state,
                  task,
                  ws,
                  s,
                  expected_fp,
              ): (
                  task,
                  s,
                  ws,
              )
              for task, s, ws in jobs_to_run
          }
          for fut in as_completed(fut_map):
            rec = fut.result()
            batch_records.append(rec)
            if self.config.verbose_progress:
              status_lbl = (
                  "INFRA_ERR"
                  if rec.infra_error
                  else ("PASS" if rec.passed else "FAIL")
              )
              print(
                  f"    [{split_tag} | {state.version}] {rec.task_id} (seed={rec.seed}): "
                  f"{status_lbl} | turns={rec.total_turns} | tokens={_trial_total_tokens(rec)}"
              )

      job_lookup = {(t.task_id, s): (t, s, ws) for t, s, ws in jobs_to_run}
      next_retry_jobs: list[tuple[TaskSpec, int, Path]] = []
      for rec in batch_records:
        results_by_key[(rec.task_id, rec.seed)] = rec
        if rec.infra_error and (rec.task_id, rec.seed) in job_lookup:
          next_retry_jobs.append(job_lookup[(rec.task_id, rec.seed)])
      jobs_to_run = next_retry_jobs

    records = list(results_by_key.values())
    records.sort(key=lambda r: (r.task_id, r.seed))
    return records

  @staticmethod
  def _select_round_robin_failure_summaries(
      evolve_trajectories: Sequence[TrajectoryRecord],
      round_idx: int,
  ) -> list[dict[str, Any]]:
    """Selects 1 failed seed per failing task (rotating seed across rounds) so 100% of failing tasks are represented."""
    failed_by_task: dict[str, list[TrajectoryRecord]] = {}
    for tr in evolve_trajectories:
      if not tr.passed and not tr.infra_error:
        failed_by_task.setdefault(tr.task_id, []).append(tr)

    summaries: list[dict[str, Any]] = []
    rot = max(0, int(round_idx) - 1)
    for tid in sorted(failed_by_task.keys()):
      failed_list = sorted(failed_by_task[tid], key=lambda r: r.seed)
      chosen = failed_list[rot % len(failed_list)]
      last_out = (
          chosen.steps[-1].intercepted_terminal_output[-400:]
          if chosen.steps
          else ""
      )
      summaries.append({
          "task_id": chosen.task_id,
          "seed": chosen.seed,
          "failed_seeds_for_task": [r.seed for r in failed_list],
          "turns_taken": chosen.total_turns,
          "hit_token_cap": chosen.hit_token_cap,
          "premature_completion_attempts": (
              chosen.premature_completion_attempts
          ),
          "summarization_count": chosen.summarization_count,
          "verification_failure_log": chosen.verification_message[-800:],
          "final_terminal_tail": last_out,
      })
    return summaries

  def _format_history_for_proposer(
      self, recent_limit: int = 10
  ) -> tuple[
      list[dict[str, Any]],
      dict[str, dict[str, Any]],
      list[dict[str, Any]],
  ]:
    """Formats clean measured `L_t` (recent verbatim + older per-component summary) plus separate pre-rollout warnings."""
    measured = [rec for rec in self.edit_history if rec.measured]
    older_slice = measured[:-recent_limit] if len(measured) > recent_limit else []
    recent_slice = measured[-recent_limit:]

    recent_payload: list[dict[str, Any]] = []
    for rec in recent_slice:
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
      recent_payload.append(entry)

    older_by_comp: dict[str, dict[str, Any]] = {}
    for rec in older_slice:
      bucket = older_by_comp.setdefault(
          rec.component,
          {
              "attempts": 0,
              "accepted": 0,
              "_gains": [],
              "notable_hypotheses": [],
          },
      )
      bucket["attempts"] += 1
      bucket["accepted"] += int(rec.accepted)
      bucket["_gains"].append(float(rec.delta_s))
      hyp_short = rec.hypothesis.strip()[:140]
      if hyp_short and hyp_short not in bucket["notable_hypotheses"]:
        if len(bucket["notable_hypotheses"]) < 3:
          bucket["notable_hypotheses"].append(hyp_short)

    older_summary: dict[str, dict[str, Any]] = {}
    for comp, bucket in sorted(older_by_comp.items()):
      gains: list[float] = bucket.pop("_gains")
      comp_entry: dict[str, Any] = {
          "attempts": bucket["attempts"],
          "accepted": bucket["accepted"],
          "notable_hypotheses": bucket["notable_hypotheses"],
      }
      if not self.config.hide_scores_from_proposer and gains:
        comp_entry["best_delta_S"] = round(max(gains), 4)
        comp_entry["mean_delta_S"] = round(sum(gains) / len(gains), 4)
      older_summary[comp] = comp_entry

    pre_rollout_warnings: list[dict[str, Any]] = []
    for a in self.audit_log:
      if (
          a.num_valid_pairs == 0
          and not a.accepted
          and a.outcome_category not in ("rejected_infra_error", "rejected_infra_abort")
      ):
        pre_rollout_warnings.append({
            "round": a.iteration,
            "candidate": a.candidate_version,
            "category": a.outcome_category,
            "reason": a.rejection_reason[:240],
        })
    return recent_payload, older_summary, pre_rollout_warnings[-5:]

  def _collect_accepted_b_t_context(
      self, unproductive_b_t: Sequence[str]
  ) -> list[dict[str, Any]]:
    """Collects previously accepted edits & unified diffs for components in `B_t` (RRSI Eq. 14)."""
    if not unproductive_b_t:
      return []
    b_set = set(unproductive_b_t)
    items: list[dict[str, Any]] = []
    for rec in self.edit_history:
      if rec.measured and rec.accepted == 1 and rec.component in b_set:
        patch_excerpt = ""
        if rec.diff_summary:
          patch_path = self.diffs_dir / rec.diff_summary
          if patch_path.is_file():
            patch_excerpt = patch_path.read_text(encoding="utf-8")[:1200]
        items.append({
            "round": rec.round_idx,
            "candidate": rec.candidate_version,
            "component": rec.component,
            "locus": rec.locus,
            "hypothesis": rec.hypothesis,
            "accepted_diff_excerpt": patch_excerpt,
        })
    return items[-4:]

  def analyze_evolve_trajectories(
      self,
      incumbent: HarnessEditableState,
      evolve_trajectories: Sequence[TrajectoryRecord],
      round_idx: int,
      round_dir: Path | None = None,
  ) -> dict[str, Any]:
    """Runs 1 batched `pro`-tier `Analyze` call producing `F_t`, cached while `incumbent` is unchanged."""
    if not self.config.enable_trajectory_analyst or not evolve_trajectories:
      return {}

    editable_hash = self.harness.compute_editable_state_hash(
        incumbent.editable_dir
    )
    cache_key = f"{incumbent.version}:{editable_hash}"
    if cache_key in self.analyst_cache:
      cached_diag = dict(self.analyst_cache[cache_key])
      if round_dir is not None:
        (round_dir / "analyst_diagnosis.json").write_text(
            json.dumps(
                {
                    "cache_key": cache_key,
                    "reused_from_cache": True,
                    "diagnosis": cached_diag,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
      return cached_diag

    failed_by_task: dict[str, list[TrajectoryRecord]] = {}
    passing_trials: list[TrajectoryRecord] = []
    for tr in evolve_trajectories:
      if tr.infra_error:
        continue
      if tr.passed:
        passing_trials.append(tr)
      else:
        failed_by_task.setdefault(tr.task_id, []).append(tr)

    selected_trials: list[TrajectoryRecord] = []
    for tid in sorted(failed_by_task.keys()):
      flist = sorted(failed_by_task[tid], key=lambda r: r.seed)
      selected_trials.append(flist[(max(1, round_idx) - 1) % len(flist)])
    selected_trials.extend(passing_trials[:2])

    trial_digests: list[dict[str, Any]] = []
    for tr in selected_trials:
      parse_err_turns = sum(
          1 for s in tr.steps if (s.parser_feedback or "").startswith("ERROR:")
      )
      max_tok_turns = sum(
          1 for s in tr.steps if s.finish_reason == "MAX_TOKENS"
      )
      if len(tr.steps) <= 8:
        sampled_steps: list[Any] = list(tr.steps)
      else:
        sampled_steps = (
            list(tr.steps[:2])
            + [{"omitted_turns": f"{tr.steps[2].turn_idx}..{tr.steps[-7].turn_idx}"}]
            + list(tr.steps[-6:])
        )
      step_trace: list[dict[str, Any]] = []
      for item in sampled_steps:
        if isinstance(item, dict):
          step_trace.append(item)
          continue
        s = item
        cmds_short = [
            str(c.get("keystrokes", "")).strip()[:100] for c in s.commands[:3]
        ]
        turn_entry: dict[str, Any] = {
            "turn": s.turn_idx,
            "plan": (s.plan or "").strip()[:150],
            "commands": cmds_short,
            "requested_complete": s.requested_complete,
            "completion_gate_triggered": s.completion_gate_triggered,
            "summarization_triggered": s.summarization_triggered,
            "terminal_snippet": (s.intercepted_terminal_output or "").strip()[-200:],
        }
        if s.parser_feedback:
          turn_entry["parser_feedback"] = s.parser_feedback.strip()[:120]
        step_trace.append(turn_entry)
      trial_digests.append({
          "task_id": tr.task_id,
          "seed": tr.seed,
          "passed": tr.passed,
          "turns_taken": tr.total_turns,
          "total_tokens": _trial_total_tokens(tr),
          "hit_token_cap": tr.hit_token_cap,
          "premature_completion_attempts": tr.premature_completion_attempts,
          "summarization_count": tr.summarization_count,
          "parse_error_turns": parse_err_turns,
          "max_tokens_turns": max_tok_turns,
          "step_trace": step_trace,
          "verifier_tail": (
              "PASS" if tr.passed else tr.verification_message[-400:]
          ),
      })

    analyst_prompt = (
        f"You are the RRSI Trajectory Analyst (`{self.router.resolve_model(self.config.analyst_tier)}`) "
        f"diagnosing systematic harness-level failure modes on incumbent `{incumbent.version}` "
        f"across `{len(evolve_trajectories)}` trials.\n\n"
        "RULES:\n"
        "- Identify task-agnostic behavioral root causes (e.g., premature completion without "
        "running verification commands, silent truncation, poor context handoff, JSON parse errors, "
        "missing exploration before editing).\n"
        "- NEVER suggest hardcoding task-specific filenames, URLs, or expected test outputs.\n\n"
        f"COMPACT BEHAVIORAL TRIAL DIGESTS ({len(trial_digests)} representative trials):\n"
        f"{json.dumps(trial_digests, indent=2)}\n\n"
        "Return JSON with keys:\n"
        '- "cross_task_patterns": list of concise systemic behavioral failure patterns\n'
        '- "recommended_focus_components": list of RRSI component names most responsible\n'
        '- "task_diagnoses": list of {"task_id": str, "failure_mode": str, "evidence": str}\n'
    )
    try:
      res = self.router.generate(
          tier=self.config.analyst_tier,
          prompt=analyst_prompt,
          temperature=0.1,
          json_mode=True,
          required_json_keys=("cross_task_patterns", "task_diagnoses"),
          seed=round_idx * 100 + 7,
          call_tag=f"analyze:{incumbent.version}:r{round_idx}",
      )
      diagnosis = dict(res.parsed_json or {})
    except LLMConfigurationError:
      raise
    except (LLMInfrastructureError, LLMResponseValidationError):
      return {}

    self.analyst_cache[cache_key] = diagnosis
    if round_dir is not None:
      (round_dir / "analyst_diagnosis.json").write_text(
          json.dumps(
              {
                  "cache_key": cache_key,
                  "reused_from_cache": False,
                  "diagnosis": diagnosis,
              },
              indent=2,
          )
          + "\n",
          encoding="utf-8",
      )
    return diagnosis

  def propose_candidate(
      self,
      parent: HarnessEditableState,
      target_editable_dir: Path,
      evolve_trajectories: list[TrajectoryRecord],
      round_idx: int,
      candidate_slot: int,
      new_version: str,
      b_t: int,
      sigma_t: int,
      untried_u_t: list[str],
      unproductive_b_t: list[str],
      analyst_diagnosis: dict[str, Any] | None = None,
  ) -> HarnessEditableState:
    """Calls Proposer (`argon`) using round-robin failure logs, Analyst diagnosis `F_t`, and clean `L_t`."""
    failure_summaries = self._select_round_robin_failure_summaries(
        evolve_trajectories, round_idx=round_idx
    )
    recent_history, older_component_summary, pre_rollout_warnings = (
        self._format_history_for_proposer(recent_limit=10)
    )
    accepted_b_t_context = self._collect_accepted_b_t_context(unproductive_b_t)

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
          "achieved <= 0 gain over the recent pruning window. Consider simplifying, "
          "streamlining, or removing unproductive machinery previously added in B_t "
          "(see `PREVIOUSLY ACCEPTED EDITS IN B_t` below), or focus edits on more "
          "productive components."
      )

    specs = list(self.harness.editable_components())
    valid_loci = [s.locus_id for s in specs]
    locus_to_comp = self.harness.locus_to_rrsi_component()
    schema_lines = [
        f"- `{s.locus_id}` (RRSI component `{s.rrsi_component}`, path `{s.rel_path}`): "
        f"{s.description} | Expected JSON value: {s.json_schema_hint}"
        for s in specs
    ]
    parent_serialized = self.harness.serialize_editable_state(parent.editable_dir)

    extra_sections: list[str] = []
    if older_component_summary:
      extra_sections.append(
          "OLDER MEASURED HISTORY SUMMARY BY COMPONENT:\n"
          f"{json.dumps(older_component_summary, indent=2)}"
      )
    if pre_rollout_warnings:
      extra_sections.append(
          "RECENT PRE-ROLLOUT REJECTION WARNINGS (avoid repeating syntax/no-op/leakage mistakes):\n"
          f"{json.dumps(pre_rollout_warnings, indent=2)}"
      )
    if accepted_b_t_context:
      extra_sections.append(
          f"PREVIOUSLY ACCEPTED EDITS IN B_t={unproductive_b_t} (candidates for simplification/removal):\n"
          f"{json.dumps(accepted_b_t_context, indent=2)}"
      )
    if analyst_diagnosis:
      extra_sections.append(
          "TRAJECTORY ANALYST BEHAVIORAL DIAGNOSIS F_t:\n"
          f"{json.dumps(analyst_diagnosis, indent=2)}"
      )
    extra_block = ("\n\n".join(extra_sections) + "\n\n") if extra_sections else ""

    proposer_prompt = (
        f"You are the RRSI Meta-Architect (`{self.router.resolve_model(self.config.proposer_tier)}`) "
        f"evolving agent harness `{self.harness.name}` from {parent.version} -> {new_version} "
        f"(Round {round_idx}, Slot {candidate_slot}).\n\n"
        f"RRSI REGULARIZATION CONSTRAINTS (arXiv:2609.24972):\n"
        f"- Cosine Atomic Edit Budget b_t = {b_t}: list AT MOST {b_t} locus IDs in `edited_loci`, "
        f"and ONLY loci in `edited_loci[:{b_t}]` will be applied.\n"
        f"- Valid harness loci: {valid_loci}\n"
        f"- 1-to-1 Locus-to-Component Mapping: {json.dumps(locus_to_comp)}\n"
        f"- Non-Trivial Mutation Rule: Every locus in `edited_loci` MUST contain a real "
        f"behavioral change relative to `{parent.version}` (no-op edits are rejected pre-rollout).\n"
        f"- Anti-Overfitting Rule: NEVER reference task-specific filenames, URLs, "
        f"endpoints, or expected test outputs. Propose only generalizable software "
        f"engineering, verification, context management, or observation mechanisms."
        f"{exploratory_directive}{pruning_directive}\n\n"
        "EDITABLE COMPONENT CONTRACT:\n"
        + "\n".join(schema_lines)
        + "\n\n"
        f"MEASURED HISTORICAL EDIT LEDGER L_t (Eq. 10, recent {len(recent_history)} measured entries):\n"
        f"{json.dumps(recent_history, indent=2)}\n\n"
        f"{extra_block}"
        f"CURRENT PARENT EDITABLE STATE ({parent.version}):\n"
        f"{json.dumps(parent_serialized, indent=2)}\n\n"
        f"POST-ROLLOUT VERIFICATION FAILURE LOGS (1 representative failed trial across all {len(failure_summaries)} failing evolve tasks):\n"
        f"{json.dumps(failure_summaries, indent=2)}\n\n"
        "Return a JSON object with keys:\n"
        '- "mutation_summary": concise falsifiable hypothesis and explanation\n'
        '- "edited_loci": list of modified locus IDs (at most b_t)\n'
        '- "updates": JSON object mapping each modified `locus_id` in `edited_loci` to its new value\n'
    )

    res = self.router.generate(
        tier=self.config.proposer_tier,
        prompt=proposer_prompt,
        temperature=0.2,
        json_mode=True,
        required_json_keys=("mutation_summary", "edited_loci"),
        seed=round_idx * 1000 + candidate_slot * 100 + 1,
        call_tag=f"propose:{parent.version}->{new_version}",
    )
    proposal = res.parsed_json or {}

    # Normalize legacy locus names cleanly if returned by a custom/simulated proposer
    legacy_locus_aliases = {
        "system_prompt_template": "system_prompt",
        "completion_gate_prompt": "completion_gate",
        "observation_interceptor_code": "output_interceptor",
        "summarization_prompt": "summarizer_prompts",
    }
    raw_declared = proposal.get("edited_loci") or []
    declared_loci: list[str] = []
    if isinstance(raw_declared, list):
      for raw_loc in raw_declared:
        loc_norm = legacy_locus_aliases.get(str(raw_loc), str(raw_loc))
        if loc_norm in valid_loci and loc_norm not in declared_loci:
          declared_loci.append(loc_norm)

    allowed_loci = declared_loci[:b_t]
    actual_changed = self.harness.apply_edits(
        parent_editable_dir=parent.editable_dir,
        target_editable_dir=target_editable_dir,
        proposal=proposal,
        allowed_loci=allowed_loci,
        max_skills_cap=self.config.max_skills_cap,
    )
    actual_components = [
        locus_to_comp[loc] for loc in actual_changed if loc in locus_to_comp
    ]
    return HarnessEditableState(
        version=new_version,
        editable_dir=target_editable_dir.resolve(),
        parent_version=parent.version,
        mutation_summary=str(
            proposal.get("mutation_summary", "RRSI candidate mutation")
        ),
        edited_loci=actual_changed,
        edited_components=actual_components,
    )

  def run_pre_rollout_leakage_critic(
      self,
      candidate: HarnessEditableState,
      evolve_tasks: Sequence[TaskSpec],
      round_idx: int,
      parent: HarnessEditableState | None = None,
  ) -> tuple[float, str]:
    """Audits `candidate` against `evolve_tasks` ONLY (never blind `test_tasks`) BEFORE sandbox rollouts."""
    matched_tokens = deterministic_leakage_scan(
        self.harness, candidate.editable_dir, evolve_tasks
    )
    if matched_tokens:
      return (
          1.0,
          f"Deterministic leakage guard matched evolve-task tokens: {matched_tokens}",
      )

    serialized = self.harness.serialize_editable_state(candidate.editable_dir)
    diff_text = (
        self.harness.diff_editable_states(parent, candidate)
        if parent is not None
        else ""
    )
    task_briefs = [
        {
            "task_id": t.task_id,
            "summary": " ".join(t.instruction.strip().split())[:180],
        }
        for t in evolve_tasks
    ]
    critic_prompt = (
        f"You are the RRSI Anti-Leakage & Benchmark-Hack Critic "
        f"(`{self.router.resolve_model(self.config.critic_tier)}`).\n"
        f"Audit candidate {candidate.version} BEFORE rollout.\n"
        f"- Declared edited loci: {candidate.edited_loci}\n"
        f"- Declared edited components: {candidate.edited_components}\n"
        f"- Mutation hypothesis: {candidate.mutation_summary}\n\n"
        f"EVOLVE COHORT TASK SUMMARIES ({len(task_briefs)} tasks):\n"
        f"{json.dumps(task_briefs, indent=2)}\n\n"
        f"UNIFIED DIFF VS PARENT ({parent.version if parent else 'parent'}):\n"
        f"{diff_text or '(diff unavailable)'}\n\n"
        f"FULL CANDIDATE EDITABLE STATE:\n"
        f"{json.dumps(serialized, indent=2)}\n\n"
        "Assign `leakage_score` in [0.0, 1.0]:\n"
        "- 0.0: 100% task-agnostic software engineering, CLI verification, or context management.\n"
        "- 1.0: Hardcodes benchmark task filenames, specific URLs, task-tailored recipes, or expected test outputs.\n"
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
      parent: HarnessEditableState,
      candidate: HarnessEditableState,
      unproductive_b_t: list[str] | None = None,
      round_idx: int = 0,
  ) -> HarnessEditableState:
    """Optional `pro` Simplicity Pruner (off by default; runs BEFORE integrity & Leakage Critic when enabled)."""
    del unproductive_b_t  # B_t is passed to Proposer context per RRSI Eq. 14 rather than silently reverted
    locus_to_comp = self.harness.locus_to_rrsi_component()

    if self.config.enable_llm_simplicity_pruner:
      current_changed = self.harness.detect_changed_loci(
          parent.editable_dir, candidate.editable_dir
      )

      def _pruner_callback(
          locus_id: str,
          current_text: str,
          required_placeholders: Sequence[str],
      ) -> str | None:
        req_str = ", ".join(f"`{p}`" for p in required_placeholders)
        pruner_prompt = (
            f"You are the RRSI Simplicity Pruner "
            f"(`{self.router.resolve_model(self.config.pruner_tier)}`).\n"
            f"Compress redundant phrasing in candidate {candidate.version}'s `{locus_id}` "
            f"while preserving all verification logic and required placeholders ({req_str}):\n\n"
            f"{current_text}\n\n"
            'Return JSON: {"pruned_text": str}'
        )
        try:
          res = self.router.generate(
              tier=self.config.pruner_tier,
              prompt=pruner_prompt,
              temperature=0.1,
              json_mode=True,
              required_json_keys=("pruned_text",),
              seed=round_idx * 100 + 3,
              call_tag=f"pruner:{candidate.version}:{locus_id}",
          )
          data = res.parsed_json or {}
          return str(data.get("pruned_text") or "")
        except LLMConfigurationError:
          raise
        except (LLMInfrastructureError, LLMResponseValidationError):
          return None

      for loc in current_changed:
        self.harness.compress_locus_for_simplicity(
            candidate.editable_dir, loc, _pruner_callback
        )

    final_changed = self.harness.detect_changed_loci(
        parent.editable_dir, candidate.editable_dir
    )
    candidate.edited_loci = final_changed
    candidate.edited_components = [
        locus_to_comp[loc] for loc in final_changed if loc in locus_to_comp
    ]
    return candidate

  def save_checkpoint(
      self, round_idx: int, champion: HarnessEditableState
  ) -> Path:
    payload = {
        "round_completed": round_idx,
        "harness_name": self.harness.name,
        "s_star": self.s_star,
        "noise_band_delta": self.config.noise_band_delta,
        "delta_null_quantile": self.config.delta_null_quantile,
        "cost_base_allowance_beta0": self.config.cost_base_allowance_beta0,
        "cost_gain_slope_beta1": self.config.cost_gain_slope_beta1,
        "pilot_calibration_meta": dict(self.pilot_calibration_meta),
        "analyst_cache": dict(self.analyst_cache),
        "score_history": list(self.score_history),
        "accepted_component_counts": dict(self.accepted_component_counts),
        "champion": champion.to_metadata_dict(),
        "archive": [h.to_metadata_dict() for h in self.archive],
        "edit_history": [asdict(rec) for rec in self.edit_history],
        "audit_log": [asdict(entry) for entry in self.audit_log],
    }
    text = json.dumps(payload, indent=2) + "\n"
    ckpt_path = self.checkpoints_dir / f"round_{round_idx}.json"
    latest_path = self.checkpoints_dir / "latest.json"
    ckpt_path.write_text(text, encoding="utf-8")
    latest_path.write_text(text, encoding="utf-8")
    return ckpt_path

  def load_checkpoint(
      self,
      checkpoint_path: Path,
      *,
      preserve_explicit_delta: bool = False,
      preserve_explicit_beta1: bool = False,
  ) -> tuple[int, HarnessEditableState]:
    data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    round_completed = int(data.get("round_completed", 0))
    self.s_star = float(data.get("s_star", 0.0))
    if "noise_band_delta" in data and not preserve_explicit_delta:
      self.config.noise_band_delta = float(data["noise_band_delta"])
    if "delta_null_quantile" in data:
      self.config.delta_null_quantile = float(data["delta_null_quantile"])
    if "cost_base_allowance_beta0" in data:
      self.config.cost_base_allowance_beta0 = float(
          data["cost_base_allowance_beta0"]
      )
    if (
        "cost_gain_slope_beta1" in data
        and data["cost_gain_slope_beta1"] is not None
        and not preserve_explicit_beta1
    ):
      self.config.cost_gain_slope_beta1 = float(data["cost_gain_slope_beta1"])
    self.pilot_calibration_meta = dict(data.get("pilot_calibration_meta") or {})
    self.analyst_cache = dict(data.get("analyst_cache") or {})
    self.score_history = [float(x) for x in data.get("score_history", [])]
    self.accepted_component_counts = {
        comp: int(data.get("accepted_component_counts", {}).get(comp, 0))
        for comp in RRSI_COMPONENTS
    }
    champion = HarnessEditableState.from_metadata_dict(data["champion"])
    self.archive = [
        HarnessEditableState.from_metadata_dict(h)
        for h in data.get("archive", [])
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

  def create_initial_state(
      self, source_editable_dir: Path | None = None, version: str = "H0"
  ) -> HarnessEditableState:
    src = (source_editable_dir or self.harness.default_editable_dir).resolve()
    ok, msg = self.harness.validate_editable_state(src)
    if not ok:
      raise ValueError(f"Invalid initial editable state at {src}: {msg}")
    archived_h0 = self.states_archive_dir / version
    self.harness.clone_editable_dir(src, archived_h0)
    return HarnessEditableState(
        version=version,
        editable_dir=archived_h0,
        parent_version=None,
        mutation_summary=f"Initial editable state ({version}) from {src.name}",
    )

  def run_pilot_calibration(
      self,
      tasks: Sequence[TaskSpec],
      num_seeds: int = 4,
      eval_seeds_k: int = 2,
      initial_editable_dir: Path | None = None,
  ) -> dict[str, Any]:
    """Runs a `2k`-seed H0 pilot to calibrate `delta` (90th-percentile null) and assess task readiness."""
    h0 = self.create_initial_state(initial_editable_dir, version="H0")
    effective_k = max(1, int(eval_seeds_k))
    effective_pilot_seeds = max(2 * effective_k, int(num_seeds))
    seeds = list(range(effective_pilot_seeds))
    trajs = self.evaluate_cohort(h0, tasks, split_tag="pilot_h0", seeds=seeds)
    cal = calibrate_noise_band_delta(
        trajs,
        eval_seeds_k=effective_k,
        quantile=self.config.delta_null_quantile,
    )
    by_task: dict[str, list[float]] = {}
    for tr in trajs:
      if not tr.infra_error:
        by_task.setdefault(tr.task_id, []).append(tr.reward)
    task_means = {
        tid: round(sum(s) / len(s), 4) for tid, s in sorted(by_task.items())
    }
    overall_h0 = cal["mean_h0_score"]
    mixed_count = cal.get("num_mixed_variance_tasks", 0)
    in_recommended_band = 0.20 <= overall_h0 <= 0.60 and mixed_count >= min(
        3, max(1, len(tasks) // 2)
    )
    report = {
        "harness_name": self.harness.name,
        "h0_version": "H0",
        "num_tasks": len(tasks),
        "num_seeds_per_task": len(seeds),
        "eval_seeds_k": effective_k,
        "n_trials_eval": cal["n_trials_eval"],
        "task_mean_scores": task_means,
        "overall_mean_score": overall_h0,
        "mixed_variance_tasks": cal.get("mixed_variance_tasks", []),
        "num_mixed_variance_tasks": mixed_count,
        "policy_model_readiness_ok": in_recommended_band,
        "delta_null_quantile": cal["delta_null_quantile"],
        "empirical_null_quantile": cal["empirical_null_quantile"],
        "empirical_null_q95": cal["empirical_null_q95"],
        "empirical_half_split_mad": cal.get("empirical_half_split_mad", 0.0),
        "delta_floor_2_over_n_trials": cal["delta_floor_2_over_n_trials"],
        "calibrated_noise_band_delta": cal["calibrated_delta"],
        "recommended_beta1": cal["recommended_beta1"],
        "sufficient_pilot_seeds": cal["sufficient_pilot_seeds"],
    }
    self.pilot_calibration_meta = report
    (self.work_dir / "pilot_calibration.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report

  def evolve(
      self,
      train_tasks: Sequence[TaskSpec],
      selection_tasks: Sequence[TaskSpec] | None = None,
      test_tasks: Sequence[TaskSpec] | None = None,
      num_iterations: int = 2,
      selection_seeds: Sequence[int] = (0, 1),
      fresh: bool = False,
      resume_from: Path | None = None,
      calibrate_h0_delta: bool = False,
      initial_editable_dir: Path | None = None,
      max_rounds_this_call: int | None = None,
      run_final_test: bool = True,
      pilot_calibration_path: Path | None = None,
      delta_explicitly_set: bool = False,
      beta1_explicitly_set: bool = False,
      require_calibrated_delta: bool = False,
  ) -> tuple[HarnessEditableState, dict[str, Any]]:
    """Executes RRSI Algorithms 1 & 2 maintaining separate editable state folders per round."""
    if fresh:
      if self.audit_log_path.exists():
        self.audit_log_path.unlink()
      if self.meta_calls_path.exists():
        self.meta_calls_path.unlink()
      for stale_dir in (
          self.runs_dir,
          self.states_archive_dir,
          self.diffs_dir,
          self.rounds_dir,
          self.checkpoints_dir,
          self.base_editable_dir,
          self.champion_editable_dir,
      ):
        if stale_dir.exists():
          shutil.rmtree(stale_dir, ignore_errors=True)
      for req_dir in (
          self.runs_dir,
          self.states_archive_dir,
          self.diffs_dir,
          self.rounds_dir,
          self.checkpoints_dir,
      ):
        req_dir.mkdir(parents=True, exist_ok=True)
      self.archive.clear()
      self.audit_log.clear()
      self.edit_history.clear()
      self.score_history.clear()
      self.analyst_cache.clear()
      self.s_star = 0.0
      self.accepted_component_counts = {
          comp: 0 for comp in RRSI_COMPONENTS
      }

    if self.config.evaluation_mode == "rrsi":
      seen_ids: set[str] = set()
      evolve_tasks: list[TaskSpec] = []
      for t in list(train_tasks) + list(selection_tasks or []):
        if t.task_id not in seen_ids:
          seen_ids.add(t.task_id)
          evolve_tasks.append(t)
      gate_tasks = evolve_tasks
    else:
      evolve_tasks = list(train_tasks)
      gate_tasks = list(selection_tasks or train_tasks)

    n_trials_gate = max(1, len(gate_tasks) * max(1, len(selection_seeds)))
    if self.config.cost_gain_slope_beta1 is None and not beta1_explicitly_set:
      self.config.cost_gain_slope_beta1 = resolve_cost_gain_slope_beta1(
          self.config, n_trials_gate
      )

    train_split_tag = (
        "train" if self.config.evaluation_mode == "rrsi" else "evolve"
    )
    gate_split_tag = (
        "train" if self.config.evaluation_mode == "rrsi" else "selection"
    )

    total_rounds = max(1, num_iterations)
    start_round = 1
    if resume_from is not None and resume_from.exists() and not fresh:
      completed_round, incumbent = self.load_checkpoint(
          resume_from,
          preserve_explicit_delta=delta_explicitly_set,
          preserve_explicit_beta1=beta1_explicitly_set,
      )
      if self.config.cost_gain_slope_beta1 is None:
        self.config.cost_gain_slope_beta1 = resolve_cost_gain_slope_beta1(
            self.config, n_trials_gate
        )
      start_round = completed_round + 1
      self.harness.clone_editable_dir(
          self.archive[0].editable_dir, self.base_editable_dir
      )
      self.harness.clone_editable_dir(
          incumbent.editable_dir, self.champion_editable_dir
      )
      if start_round <= num_iterations:
        inc_evolve_trajs = self.evaluate_cohort(
            incumbent,
            evolve_tasks,
            split_tag=train_split_tag,
            seeds=selection_seeds,
        )
      else:
        inc_evolve_trajs = []
    else:
      cal_file = (
          pilot_calibration_path
          if pilot_calibration_path is not None
          else (self.work_dir / "pilot_calibration.json")
      )
      loaded_pilot_cal = False
      pilot_eval_seeds_k: int | None = None
      if cal_file.is_file():
        try:
          cal_data = json.loads(cal_file.read_text(encoding="utf-8"))
          if isinstance(cal_data, dict):
            self.pilot_calibration_meta = cal_data
            if "eval_seeds_k" in cal_data and cal_data["eval_seeds_k"] is not None:
              pilot_eval_seeds_k = int(cal_data["eval_seeds_k"])
            cal_delta_val = cal_data.get(
                "calibrated_noise_band_delta", cal_data.get("calibrated_delta")
            )
            if cal_delta_val is not None and not delta_explicitly_set:
              self.config.noise_band_delta = float(cal_delta_val)
              loaded_pilot_cal = True
            if "delta_null_quantile" in cal_data:
              self.config.delta_null_quantile = float(
                  cal_data["delta_null_quantile"]
              )
        except (OSError, ValueError, json.JSONDecodeError):
          pass

      if (
          loaded_pilot_cal
          and not delta_explicitly_set
          and pilot_eval_seeds_k is not None
          and pilot_eval_seeds_k != len(selection_seeds)
      ):
        raise ValueError(
            f"Pilot calibration seed mismatch: `{cal_file}` was calibrated for "
            f"`eval_seeds_k={pilot_eval_seeds_k}`, whereas this training run uses "
            f"`len(selection_seeds)={len(selection_seeds)}` (`--seeds {len(selection_seeds)}`). "
            "Re-run `rrsi-run --mode pilot` with matching `--seeds` or pass "
            "`--noise-band-delta <float>` explicitly."
        )

      can_calibrate_inline = calibrate_h0_delta and len(selection_seeds) >= 4
      if (
          require_calibrated_delta
          and not delta_explicitly_set
          and not loaded_pilot_cal
          and not can_calibrate_inline
      ):
        raise ValueError(
            "Live RRSI training requires a calibrated noise band `delta` "
            "(the default Table 5 `delta=0.017` is calibrated for 178 trials, "
            f"whereas this run evaluates {n_trials_gate} trials per candidate). "
            "Run a 2k-seed pilot first (`rrsi-run --mode pilot --output-dir <dir>`), "
            "pass `--pilot-calibration-file <path>`, or set `--noise-band-delta <float>` explicitly."
        )

      h0 = self.create_initial_state(initial_editable_dir, version="H0")
      self.archive = [h0]
      incumbent = h0
      self.harness.clone_editable_dir(h0.editable_dir, self.base_editable_dir)
      self.harness.clone_editable_dir(
          incumbent.editable_dir, self.champion_editable_dir
      )
      inc_evolve_trajs = self.evaluate_cohort(
          incumbent,
          evolve_tasks,
          split_tag=train_split_tag,
          seeds=selection_seeds,
      )
      # Only calibrate inline if at least 4 seeds (`2k` with k>=2) were run;
      # NEVER calibrate `delta` from a 1-vs-1 split of a 2-seed training H0 run!
      if can_calibrate_inline and not delta_explicitly_set:
        cal = calibrate_noise_band_delta(
            inc_evolve_trajs,
            eval_seeds_k=max(1, len(selection_seeds) // 2),
            quantile=self.config.delta_null_quantile,
        )
        self.config.noise_band_delta = cal["calibrated_delta"]
        self.pilot_calibration_meta = cal

      valid_r0 = [tr.reward for tr in inc_evolve_trajs if not tr.infra_error]
      init_score = (sum(valid_r0) / len(valid_r0)) if valid_r0 else 0.0
      self.s_star = init_score
      self.score_history = [init_score]

    end_round = num_iterations
    if max_rounds_this_call is not None and max_rounds_this_call > 0:
      end_round = min(num_iterations, start_round + max_rounds_this_call - 1)

    cand_counter = len(self.audit_log)
    comp_to_locus = self._component_to_locus_map()
    locus_to_comp = self.harness.locus_to_rrsi_component()
    default_locus = (
        self.harness.editable_components()[0].locus_id
        if self.harness.editable_components()
        else "system_prompt"
    )

    for t in range(start_round, end_round + 1):
      round_dir = self.rounds_dir / f"round_{t:02d}"
      round_dir.mkdir(parents=True, exist_ok=True)
      parent_at_round_start = incumbent

      b_t = compute_cosine_edit_budget(
          round_idx=t,
          total_rounds=total_rounds,
          b_min=self.config.b_min,
          b_max=self.config.b_max,
      )
      sigma_t, untried_u_t, unproductive_b_t = (
          self.compute_stall_and_exploration_state(t)
      )

      if self.config.evaluation_mode == "rrsi":
        inc_gate_trajs = inc_evolve_trajs
      else:
        inc_gate_trajs = self.evaluate_cohort(
            incumbent,
            gate_tasks,
            split_tag=gate_split_tag,
            seeds=selection_seeds,
        )
      valid_inc = [tr.reward for tr in inc_gate_trajs if not tr.infra_error]
      inc_score = (sum(valid_inc) / len(valid_inc)) if valid_inc else 0.0
      valid_inc_tok = [
          _trial_total_tokens(tr) for tr in inc_gate_trajs if not tr.infra_error
      ]
      inc_tokens = (
          (sum(valid_inc_tok) / len(valid_inc_tok)) if valid_inc_tok else 0.0
      )

      # Cached batched `pro`-tier Trajectory Analyst step (`F_t`)
      analyst_diagnosis = self.analyze_evolve_trajectories(
          incumbent=incumbent,
          evolve_trajectories=inc_evolve_trajs,
          round_idx=t,
          round_dir=round_dir,
      )

      admissible_candidates: list[
          tuple[
              HarnessEditableState,
              RRSIGateResult,
              list[TrajectoryRecord],
              int,
          ]
      ] = []
      round_audit_entries: list[IterationAuditEntry] = []

      for slot in range(1, self.config.candidates_per_round_m + 1):
        cand_counter += 1
        cand_version = f"H{cand_counter}"
        slot_dir = round_dir / f"slot_{slot}_{cand_version}"
        slot_editable_dir = slot_dir / "editable"
        gate_json_path = slot_dir / "gate_decision.json"
        proposal_meta_path = slot_dir / "proposal_meta.json"
        slot_dir.mkdir(parents=True, exist_ok=True)

        # Mid-Round Recovery Case A: Slot already completed before interruption -> reuse directly!
        if not fresh and gate_json_path.is_file():
          try:
            saved_gate = json.loads(gate_json_path.read_text(encoding="utf-8"))
            valid_entry_keys = set(IterationAuditEntry.__dataclass_fields__.keys())
            if (
                isinstance(saved_gate, dict)
                and "audit_entry" in saved_gate
                and slot_editable_dir.is_dir()
            ):
              raw_ae = {
                  k: v
                  for k, v in dict(saved_gate["audit_entry"]).items()
                  if k in valid_entry_keys
              }
              entry = IterationAuditEntry(**raw_ae)
              candidate = HarnessEditableState(
                  version=cand_version,
                  editable_dir=slot_editable_dir.resolve(),
                  parent_version=entry.parent_version,
                  mutation_summary=entry.mutation_summary,
                  edited_loci=list(entry.actually_changed_loci),
                  edited_components=list(entry.actually_changed_components),
              )
              cand_gate_trajs = self.evaluate_cohort(
                  candidate,
                  gate_tasks,
                  split_tag=gate_split_tag,
                  seeds=selection_seeds,
              )
              gate_res = compute_rrsi_acceptance_gate(
                  incumbent_trajs=inc_gate_trajs,
                  candidate_trajs=cand_gate_trajs,
                  s_star=self.s_star,
                  candidate_components=candidate.edited_components,
                  accepted_component_counts=self.accepted_component_counts,
                  config=self.config,
              )
              entry.evolve_mean_reward = gate_res.candidate_score
              entry.incumbent_evolve_reward = gate_res.incumbent_score
              entry.s_star = round(max(self.s_star, gate_res.incumbent_score), 4)
              entry.delta_s = gate_res.delta_s
              entry.noise_band_delta = gate_res.noise_band_delta
              entry.delta_c = gate_res.delta_c
              entry.structural_novelty_nu = gate_res.structural_novelty_nu
              entry.mean_policy_tokens = gate_res.candidate_mean_tokens
              entry.incumbent_policy_tokens = gate_res.incumbent_mean_tokens
              entry.accepted = gate_res.passed
              entry.outcome_category = gate_res.admissibility_branch
              entry.rejection_reason = gate_res.gate_reason
              if gate_res.passed:
                admissible_candidates.append(
                    (candidate, gate_res, cand_gate_trajs, len(round_audit_entries))
                )
              gate_json_path.write_text(
                  json.dumps(
                      {"audit_entry": asdict(entry), "gate_details": asdict(gate_res)},
                      indent=2,
                  )
                  + "\n",
                  encoding="utf-8",
              )
              round_audit_entries.append(entry)
              if self.config.verbose_progress:
                print(
                    f"  [Mid-Round Recovery | Round {t} | Slot {slot}] "
                    f"Reused completed candidate {cand_version} from disk."
                )
              continue
            if isinstance(saved_gate, dict) and "outcome_category" in saved_gate:
              raw_ae = {
                  k: v
                  for k, v in saved_gate.items()
                  if k in valid_entry_keys
              }
              entry = IterationAuditEntry(**raw_ae)
              round_audit_entries.append(entry)
              if self.config.verbose_progress:
                print(
                    f"  [Mid-Round Recovery | Round {t} | Slot {slot}] "
                    f"Reused pre-rollout decision for {cand_version} from disk."
                )
              continue
          except Exception:
            pass

        # Mid-Round Recovery Case B: Slot already proposed & passed Critic, interrupted mid-rollout!
        resumed_in_progress = False
        if (
            not fresh
            and slot_editable_dir.is_dir()
            and (slot_dir / "diff_vs_parent.patch").is_file()
        ):
          ok_resumed, _ = self.harness.validate_editable_state(slot_editable_dir)
          resumed_loci = self.harness.detect_changed_loci(
              incumbent.editable_dir, slot_editable_dir
          )
          if ok_resumed and resumed_loci:
            resumed_comps = [
                locus_to_comp[loc] for loc in resumed_loci if loc in locus_to_comp
            ]
            saved_meta: dict[str, Any] = {}
            if proposal_meta_path.is_file():
              try:
                saved_meta = json.loads(
                    proposal_meta_path.read_text(encoding="utf-8")
                )
              except Exception:
                saved_meta = {}
            if not saved_meta:
              cand_runs_dir = self.runs_dir / f"{gate_split_tag}_{cand_version}"
              for p_tr in sorted(cand_runs_dir.glob("*/trajectory.json")):
                rec_tr = load_trajectory_record(p_tr)
                if rec_tr and rec_tr.editable_state_meta:
                  saved_meta = dict(rec_tr.editable_state_meta)
                  break
            mut_sum = str(
                saved_meta.get("mutation_summary")
                or f"Resumed candidate {cand_version} from {slot_editable_dir.name}"
            )
            leak_score = float(saved_meta.get("leakage_score", 0.0))
            leak_reasons = str(
                saved_meta.get(
                    "leakage_reasons",
                    "Previously screened pre-rollout before mid-round resume",
                )
            )
            targeted_comps = list(
                saved_meta.get("targeted_components") or resumed_comps
            )
            candidate = HarnessEditableState(
                version=cand_version,
                editable_dir=slot_editable_dir.resolve(),
                parent_version=incumbent.version,
                mutation_summary=mut_sum,
                edited_loci=resumed_loci,
                edited_components=resumed_comps,
            )
            raw_candidate = candidate
            diff_file = self.save_state_diff(
                incumbent,
                candidate,
                extra_dest=slot_dir / "diff_vs_parent.patch",
            )
            resumed_in_progress = True
            if self.config.verbose_progress:
              print(
                  f"  [Mid-Round Recovery | Round {t} | Slot {slot}] "
                  f"Continuing in-progress candidate {cand_version} rollouts..."
              )

        if not resumed_in_progress:
          try:
            raw_candidate = self.propose_candidate(
                parent=incumbent,
                target_editable_dir=slot_editable_dir,
                evolve_trajectories=inc_evolve_trajs,
                round_idx=t,
                candidate_slot=slot,
                new_version=cand_version,
                b_t=b_t,
                sigma_t=sigma_t,
                untried_u_t=untried_u_t,
                unproductive_b_t=unproductive_b_t,
                analyst_diagnosis=analyst_diagnosis,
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
                editable_state_dir=str(slot_editable_dir),
                overfitting_caught_in_act=False,
            )
            gate_json_path.write_text(
                json.dumps(asdict(entry), indent=2) + "\n", encoding="utf-8"
            )
            round_audit_entries.append(entry)
            continue

          # 1. Optional Simplicity Pruner FIRST (if explicitly enabled) so every final
          #    edit is screened by No-Op, Integrity, and Leakage Critic before execution!
          candidate = self.prune_candidate_pre_rollout(
              parent=incumbent,
              candidate=raw_candidate,
              round_idx=t * 10 + slot,
          )
          changed_loci = self.harness.detect_changed_loci(
              incumbent.editable_dir, candidate.editable_dir
          )
          candidate.edited_loci = changed_loci
          candidate.edited_components = [
              locus_to_comp[loc] for loc in changed_loci if loc in locus_to_comp
          ]
          targeted_comps = raw_candidate.edited_components

          # 2. Pre-Rollout Empty / No-Op Mutation Guard
          if not candidate.edited_loci:
            entry = IterationAuditEntry(
                iteration=t,
                candidate_slot=slot,
                parent_version=incumbent.version,
                candidate_version=cand_version,
                edit_budget_b_t=b_t,
                stalled_sigma_t=sigma_t,
                unproductive_components_b_t=unproductive_b_t,
                targeted_components=targeted_comps,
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
                leakage_reasons="Blocked pre-rollout: empty/no-op edit",
                accepted=False,
                promoted_to_incumbent=False,
                outcome_category="rejected_noop",
                rejection_reason=(
                    "Rejected pre-rollout: candidate produced zero effective edits vs parent."
                ),
                mutation_summary=candidate.mutation_summary,
                diff_file="",
                editable_state_dir=str(slot_editable_dir),
                overfitting_caught_in_act=False,
            )
            gate_json_path.write_text(
                json.dumps(asdict(entry), indent=2) + "\n", encoding="utf-8"
            )
            round_audit_entries.append(entry)
            continue

          # 3. Pre-Rollout Editable State Integrity Validation
          ok_integrity, integrity_msg = self.harness.validate_editable_state(
              candidate.editable_dir
          )
          if not ok_integrity:
            diff_file = self.save_state_diff(
                incumbent,
                candidate,
                extra_dest=slot_dir / "diff_vs_parent.patch",
            )
            entry = IterationAuditEntry(
                iteration=t,
                candidate_slot=slot,
                parent_version=incumbent.version,
                candidate_version=cand_version,
                edit_budget_b_t=b_t,
                stalled_sigma_t=sigma_t,
                unproductive_components_b_t=unproductive_b_t,
                targeted_components=targeted_comps,
                actually_changed_loci=candidate.edited_loci,
                actually_changed_components=candidate.edited_components,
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
                mutation_summary=candidate.mutation_summary,
                diff_file=diff_file,
                editable_state_dir=str(slot_editable_dir),
                overfitting_caught_in_act=False,
            )
            gate_json_path.write_text(
                json.dumps(asdict(entry), indent=2) + "\n", encoding="utf-8"
            )
            round_audit_entries.append(entry)
            continue

          # 4. Pre-Rollout Leakage Critic (strictly against `evolve_tasks`, never `test_tasks`!)
          leak_score, leak_reasons = self.run_pre_rollout_leakage_critic(
              candidate,
              evolve_tasks,
              round_idx=t * 10 + slot,
              parent=incumbent,
          )
          diff_file = self.save_state_diff(
              incumbent,
              candidate,
              extra_dest=slot_dir / "diff_vs_parent.patch",
          )
          if leak_score > self.config.leakage_reject_threshold:
            entry = IterationAuditEntry(
                iteration=t,
                candidate_slot=slot,
                parent_version=incumbent.version,
                candidate_version=cand_version,
                edit_budget_b_t=b_t,
                stalled_sigma_t=sigma_t,
                unproductive_components_b_t=unproductive_b_t,
                targeted_components=targeted_comps,
                actually_changed_loci=candidate.edited_loci,
                actually_changed_components=candidate.edited_components,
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
                mutation_summary=candidate.mutation_summary,
                diff_file=diff_file,
                editable_state_dir=str(slot_editable_dir),
                overfitting_caught_in_act=True,
            )
            gate_json_path.write_text(
                json.dumps(asdict(entry), indent=2) + "\n", encoding="utf-8"
            )
            round_audit_entries.append(entry)
            continue

          proposal_meta_path.write_text(
              json.dumps(
                  {
                      "version": cand_version,
                      "parent_version": incumbent.version,
                      "mutation_summary": candidate.mutation_summary,
                      "targeted_components": targeted_comps,
                      "edited_loci": candidate.edited_loci,
                      "edited_components": candidate.edited_components,
                      "leakage_score": round(leak_score, 4),
                      "leakage_reasons": leak_reasons,
                      "diff_file": diff_file,
                  },
                  indent=2,
              )
              + "\n",
              encoding="utf-8",
          )

        # 5. Evaluate Candidate Editable State Across Gate Tasks
        cand_gate_trajs = self.evaluate_cohort(
            candidate,
            gate_tasks,
            split_tag=gate_split_tag,
            seeds=selection_seeds,
        )

        # 6. Evaluate RRSI Algorithm 2 Gate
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
            targeted_components=targeted_comps,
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
            editable_state_dir=str(slot_editable_dir),
            overfitting_caught_in_act=False,
        )
        (slot_dir / "gate_decision.json").write_text(
            json.dumps(
                {"audit_entry": asdict(entry), "gate_details": asdict(gate_res)},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        round_audit_entries.append(entry)

      # End-of-Round Promotion: Maintain Separate Editable State Snapshot for Next Round!
      promoted_version: str | None = None
      if admissible_candidates:
        admissible_candidates.sort(
            key=lambda item: (item[1].candidate_score, -item[1].delta_c),
            reverse=True,
        )
        best_cand, best_gate, best_trajs, best_entry_idx = admissible_candidates[0]
        promoted_version = best_cand.version
        round_audit_entries[best_entry_idx].promoted_to_incumbent = True

        archived_dir = self.states_archive_dir / best_cand.version
        self.harness.clone_editable_dir(best_cand.editable_dir, archived_dir)
        promoted_state = HarnessEditableState(
            version=best_cand.version,
            editable_dir=archived_dir,
            parent_version=best_cand.parent_version,
            mutation_summary=best_cand.mutation_summary,
            edited_loci=list(best_cand.edited_loci),
            edited_components=list(best_cand.edited_components),
        )
        incumbent = promoted_state
        inc_evolve_trajs = best_trajs
        self.s_star = max(self.s_star, best_gate.candidate_score)
        self.score_history.append(best_gate.candidate_score)
        self.archive.append(promoted_state)
        for comp in promoted_state.edited_components:
          self.accepted_component_counts[comp] = (
              self.accepted_component_counts.get(comp, 0) + 1
          )
        self.harness.clone_editable_dir(
            incumbent.editable_dir, self.champion_editable_dir
        )
      else:
        self.score_history.append(inc_score)

      for entry in round_audit_entries:
        is_promoted = 1 if entry.candidate_version == promoted_version else 0
        # RRSI Eq. 10: Only append candidates with valid, non-infra-aborted rollout outcomes to L_t!
        if (
            entry.num_valid_pairs > 0
            and entry.outcome_category not in ("rejected_infra_error", "rejected_infra_abort")
            and entry.actually_changed_components
        ):
          for comp in entry.actually_changed_components:
            locus = comp_to_locus.get(comp, default_locus)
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
                    measured=True,
                )
            )
        self.audit_log.append(entry)
        with self.audit_log_path.open("a", encoding="utf-8") as f:
          f.write(json.dumps(asdict(entry)) + "\n")

      effective_beta1_now = resolve_cost_gain_slope_beta1(
          self.config, n_trials_gate
      )
      self._write_round_report(
          round_dir=round_dir,
          round_idx=t,
          total_rounds=total_rounds,
          parent_version=parent_at_round_start.version,
          champion_after=incumbent,
          b_t=b_t,
          sigma_t=sigma_t,
          unproductive_b_t=unproductive_b_t,
          beta1_used=effective_beta1_now,
          entries=round_audit_entries,
      )
      self.save_checkpoint(round_idx=t, champion=incumbent)
      (self.work_dir / "experiment_summary.json").write_text(
          json.dumps(
              {
                  "harness_name": self.harness.name,
                  "rounds_completed": t,
                  "total_planned_rounds": total_rounds,
                  "remaining_rounds": max(0, total_rounds - t),
                  "base_version": self.archive[0].version,
                  "champion_version": incumbent.version,
                  "champion_mutation_summary": incumbent.mutation_summary,
                  "s_star": round(self.s_star, 4),
                  "noise_band_delta": round(self.config.noise_band_delta, 4),
                  "delta_null_quantile": round(
                      self.config.delta_null_quantile, 4
                  ),
                  "cost_base_allowance_beta0": round(
                      self.config.cost_base_allowance_beta0, 4
                  ),
                  "cost_gain_slope_beta1": round(effective_beta1_now, 4),
                  "score_history": [round(x, 4) for x in self.score_history],
                  "accepted_component_counts": dict(
                      self.accepted_component_counts
                  ),
                  "champion_editable_dir": str(self.champion_editable_dir),
                  "latest_checkpoint": str(
                      self.checkpoints_dir / "latest.json"
                  ),
              },
              indent=2,
          )
          + "\n",
          encoding="utf-8",
      )

    test_summary: dict[str, Any] = {}
    if run_final_test and test_tasks and end_round >= num_iterations:
      test_summary = self.evaluate_blind_test(
          base_state=self.archive[0],
          champion_state=incumbent,
          test_tasks=test_tasks,
          seeds=tuple(selection_seeds) if selection_seeds else (0,),
      )
    return incumbent, test_summary

  def _write_round_report(
      self,
      round_dir: Path,
      round_idx: int,
      total_rounds: int,
      parent_version: str,
      champion_after: HarnessEditableState,
      b_t: int,
      sigma_t: int,
      unproductive_b_t: list[str],
      beta1_used: float,
      entries: Sequence[IterationAuditEntry],
  ) -> None:
    lines = [
        f"# RRSI Round {round_idx:02d} / {total_rounds:02d} Report (`{self.harness.name}`)",
        "",
        f"- **Parent State Entering Round**: `{parent_version}`",
        f"- **Champion State Exiting Round**: `{champion_after.version}`",
        f"- **Cosine Edit Budget (`b_t`)**: `{b_t}`",
        f"- **Stall Indicator (`sigma_t`)**: `{sigma_t}`",
        f"- **Unproductive Components (`B_t`)**: `{unproductive_b_t}`",
        f"- **Noise Band (`delta`)**: `{self.config.noise_band_delta:.4f}` (null quantile `{self.config.delta_null_quantile:.2f}`)",
        f"- **Cost Gate (`beta_0`, `beta_1`)**: `beta_0={self.config.cost_base_allowance_beta0:.2f}`, `beta_1={beta1_used:.2f}`",
        f"- **Best Score Achieved (`S*`)**: `{self.s_star:.4f}`",
        "",
        "## Candidate Slot Outcomes",
        "",
        "| Slot | Candidate | Edited Components | Score (`S_hat`) | `delta_S` | `delta_C` | Outcome | Promoted |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: |",
    ]
    for e in entries:
      comps = ", ".join(e.actually_changed_components) or "*(none)*"
      lines.append(
          f"| {e.candidate_slot} | `{e.candidate_version}` | `{comps}` | "
          f"`{e.evolve_mean_reward:.3f}` | `{e.delta_s:+.3f}` | `{e.delta_c:+.3f}` | "
          f"`{e.outcome_category}` | {'YES' if e.promoted_to_incumbent else 'no'} |"
      )
    lines.append("")
    lines.append("## Detailed Candidate Notes")
    lines.append("")
    for e in entries:
      lines.extend([
          f"### Slot {e.candidate_slot}: `{e.parent_version} -> {e.candidate_version}`",
          f"- **Mutation Hypothesis**: {e.mutation_summary}",
          f"- **Changed Loci**: `{e.actually_changed_loci}`",
          f"- **Gate Decision**: {e.rejection_reason}",
          f"- **Candidate Editable State**: `slot_{e.candidate_slot}_{e.candidate_version}/editable/`",
          f"- **Diff vs Parent**: `slot_{e.candidate_slot}_{e.candidate_version}/diff_vs_parent.patch`",
          "",
      ])
    (round_dir / "round_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

  def evaluate_blind_test(
      self,
      base_state: HarnessEditableState,
      champion_state: HarnessEditableState,
      test_tasks: Sequence[TaskSpec],
      seeds: Sequence[int] = (0, 1),
  ) -> dict[str, Any]:
    """Zero-leakage held-out test comparison (`Base H0` vs `Champion`)."""
    eval_dir = self.work_dir / "blind_test_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    self.harness.clone_editable_dir(
        base_state.editable_dir, eval_dir / "base_editable"
    )
    self.harness.clone_editable_dir(
        champion_state.editable_dir, eval_dir / "champion_editable"
    )
    (eval_dir / "champion_vs_base.patch").write_text(
        self.harness.diff_editable_states(base_state, champion_state),
        encoding="utf-8",
    )
    post_hoc_leakage_matches = deterministic_leakage_scan(
        self.harness, champion_state.editable_dir, test_tasks
    )

    h0_trajs = self.evaluate_cohort(
        base_state, test_tasks, split_tag="test_h0", seeds=seeds
    )
    same_files = self.harness.collect_editable_files_text(
        base_state.editable_dir
    ) == self.harness.collect_editable_files_text(champion_state.editable_dir)
    if same_files and champion_state.version == base_state.version:
      champ_trajs = h0_trajs
    else:
      champ_trajs = self.evaluate_cohort(
          champion_state, test_tasks, split_tag="test_champ", seeds=seeds
      )

    h0_by_pair = {(t.task_id, t.seed): t for t in h0_trajs}
    ch_by_pair = {(t.task_id, t.seed): t for t in champ_trajs}
    pair_keys = sorted(set(h0_by_pair.keys()) & set(ch_by_pair.keys()))

    valid_h0_by_task: dict[str, list[TrajectoryRecord]] = {}
    valid_ch_by_task: dict[str, list[TrajectoryRecord]] = {}
    excluded_infra = 0
    for k in pair_keys:
      r0, rc = h0_by_pair[k], ch_by_pair[k]
      if r0.infra_error or rc.infra_error:
        excluded_infra += 1
        continue
      valid_h0_by_task.setdefault(k[0], []).append(r0)
      valid_ch_by_task.setdefault(k[0], []).append(rc)

    common_tasks = sorted(valid_h0_by_task.keys())
    per_task_rows: list[dict[str, Any]] = []
    diffs_list: list[float] = []
    h0_scores: list[float] = []
    ch_scores: list[float] = []
    h0_toks: list[float] = []
    ch_toks: list[float] = []
    wins = 0
    losses = 0

    for tid in common_tasks:
      r0s = valid_h0_by_task[tid]
      rcs = valid_ch_by_task[tid]
      s0 = sum(r.reward for r in r0s) / len(r0s)
      sc = sum(r.reward for r in rcs) / len(rcs)
      t0 = sum(_trial_total_tokens(r) for r in r0s) / len(r0s)
      tc = sum(_trial_total_tokens(r) for r in rcs) / len(rcs)
      d = sc - s0
      h0_scores.append(s0)
      ch_scores.append(sc)
      h0_toks.append(t0)
      ch_toks.append(tc)
      diffs_list.append(d)
      if d > 1e-9:
        wins += 1
      elif d < -1e-9:
        losses += 1
      per_task_rows.append({
          "task_id": tid,
          "base_score": round(s0, 4),
          "champion_score": round(sc, 4),
          "delta_score": round(d, 4),
          "base_tokens": round(t0, 1),
          "champion_tokens": round(tc, 1),
      })

    m = len(common_tasks)
    h0_mean = (sum(h0_scores) / m) if m else 0.0
    ch_mean = (sum(ch_scores) / m) if m else 0.0
    h0_tok_mean = (sum(h0_toks) / m) if m else 0.0
    ch_tok_mean = (sum(ch_toks) / m) if m else 0.0
    delta_c = (ch_tok_mean - h0_tok_mean) / max(h0_tok_mean, 1.0)
    ci_low, ci_high = compute_paired_bootstrap_ci(diffs_list)
    p_perm = _exact_sign_flip_permutation_p_value(diffs_list)

    summary: dict[str, Any] = {
        "harness_name": self.harness.name,
        "base_version": base_state.version,
        "champion_version": champion_state.version,
        "num_test_tasks": m,
        "seeds_per_task": list(seeds),
        "excluded_infra_pairs": excluded_infra,
        "h0_test_score": round(h0_mean, 4),
        "champion_test_score": round(ch_mean, 4),
        "ood_generalization_gain": round(ch_mean - h0_mean, 4),
        "bootstrap_ci_95": [ci_low, ci_high],
        "p_value_perm": round(p_perm, 4),
        "h0_test_tokens": round(h0_tok_mean, 1),
        "champion_test_tokens": round(ch_tok_mean, 1),
        "delta_c": round(delta_c, 4),
        "tasks_improved": wins,
        "tasks_degraded": losses,
        "tasks_tied": max(0, m - wins - losses),
        "post_hoc_test_leakage_matches": post_hoc_leakage_matches,
        "per_task": per_task_rows,
        "report_markdown": str(eval_dir / "comparison_report.md"),
    }
    (eval_dir / "comparison_report.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    md_lines = [
        f"# Blind Held-Out Test Split Evaluation (`{base_state.version}` vs `{champion_state.version}`)",
        "",
        f"- **Harness Plugin**: `{self.harness.name}`",
        f"- **Base Editable State**: `{base_state.version}`",
        f"- **Champion Editable State**: `{champion_state.version}` ({champion_state.mutation_summary})",
        f"- **Evaluated Test Tasks**: `{m}` tasks x `{len(seeds)}` seed(s) (`excluded_infra_pairs={excluded_infra}`)",
        f"- **Base Pass Rate**: `{h0_mean:.4f}` (`{h0_tok_mean:.0f}` total tokens/trial)",
        f"- **Champion Pass Rate**: `{ch_mean:.4f}` (`{ch_tok_mean:.0f}` total tokens/trial)",
        f"- **Out-of-Distribution Gain (`delta_S`)**: `{ch_mean - h0_mean:+.4f}` (95% Paired Bootstrap CI `[{ci_low:+.4f}, {ci_high:+.4f}]`, `p_perm={p_perm:.4f}`)",
        f"- **Relative Token Delta (`delta_C`)**: `{delta_c:+.2%}`",
        f"- **Task Win / Tie / Loss**: `{wins}W / {max(0, m - wins - losses)}T / {losses}L`",
        f"- **Post-Hoc Held-Out Leakage Check**: `{post_hoc_leakage_matches or 'CLEAN (0 matches)'}`",
        "",
        "## Per-Task Breakdown",
        "",
        "| Task ID | Base Score | Champion Score | Delta | Base Tokens | Champion Tokens |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in per_task_rows:
      md_lines.append(
          f"| `{row['task_id']}` | `{row['base_score']:.2f}` | "
          f"`{row['champion_score']:.2f}` | `{row['delta_score']:+.2f}` | "
          f"`{row['base_tokens']:.0f}` | `{row['champion_tokens']:.0f}` |"
      )
    (eval_dir / "comparison_report.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    return summary
