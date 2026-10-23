"""RRSI (arXiv:2609.24972) + AIDE^2 (arXiv:2609.26457) Optimizer for Terminus-2.

Implements the complete, audit-hardened Regularized Recursive Self-Improvement loop:

1. Three-Split Separation (AIDE^2):
   - T_train (Public): trajectories, terminal outputs, and rewards visible to Proposer.
   - T_sel   (Private): multi-seed paired evaluation visible ONLY to Selector gate;
     completely hidden from `proposal_history` shown to the Proposer.
   - T_test  (Held-Out): evaluated once at the end to measure OOD generalization.

2. Proposal Regularization (RRSI):
   - Temporally Annealed Edit Budget: k_t = max(k_min, floor(k_0 * gamma^(t-1)))
   - UCB-guided Locus Exploration credited strictly to `actually_changed_loci`.
   - Full 5-locus visibility + rich failure traces (commands + terminal outputs).

3. Selection Regularization (RRSI + AIDE^2):
   - Pre-Rollout Placeholder & AST Integrity Check.
   - Pre-Rollout Deterministic String-Match + 5-Locus LLM Leakage Critic (fail-closed):
     Rejects leaky proposals BEFORE running any Train or Selection containers.
   - Leave-One-Out Locus Ablation Pruner on Train (respecting k_t, re-verified,
     saving `.patch` AFTER pruning).
   - Paired Incumbent Re-Evaluation in the same batch as each candidate.
   - Task-Clustered Sign-Flip Permutation + Paired t-Test Gate with Bonferroni
     correction, non-zero minimum effect floor, and complexity penalty
     Delta_reg = d_bar - lambda_comp * Delta_Omega_comp.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import dataclass, field
import difflib
import itertools
import json
import math
from pathlib import Path
from typing import Any

from rrsi_exp.gemini_tiered_client import GeminiTieredRouter
from rrsi_exp.terminus2_local_harness import (
    SkillDocument,
    TerminalBenchTask,
    Terminus2HarnessConfig,
    Terminus2LocalRunner,
    TrajectoryRecord,
    validate_harness_integrity,
)

HARNESS_LOCI = (
    "completion_gate_prompt",
    "observation_interceptor_code",
    "skills",
    "system_prompt_template",
    "summarization_prompt",
)

PROPOSER_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "required": [
        "failure_diagnosis",
        "mutation_summary",
        "completion_gate_prompt",
        "observation_interceptor_code",
        "system_prompt_template",
        "summarization_prompt",
        "skills",
    ],
    "properties": {
        "failure_diagnosis": {"type": "STRING"},
        "mutation_summary": {"type": "STRING"},
        "completion_gate_prompt": {"type": "STRING"},
        "observation_interceptor_code": {"type": "STRING"},
        "system_prompt_template": {"type": "STRING"},
        "summarization_prompt": {"type": "STRING"},
        "skills": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "required": ["name", "description", "body"],
                "properties": {
                    "name": {"type": "STRING"},
                    "description": {"type": "STRING"},
                    "body": {"type": "STRING"},
                },
            },
        },
    },
}

CRITIC_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "required": ["leakage_score", "leakage_reasons"],
    "properties": {
        "leakage_score": {"type": "NUMBER"},
        "leakage_reasons": {"type": "STRING"},
        "pruned_completion_gate_prompt": {"type": "STRING"},
    },
}


@dataclass
class RRSIRegularizationConfig:
  """Hyperparameters governing RRSI + AIDE^2 Proposal and Selection Regularization."""

  initial_edit_budget: int = 3          # k_0: max loci editable at iteration 1
  min_edit_budget: int = 1              # k_min: floor edit budget
  budget_decay_gamma: float = 0.85      # Temporal annealing rate gamma in (0, 1)
  ucb_exploration_c: float = 0.60       # UCB exploration bonus c_ucb
  lambda_complexity: float = 0.02       # Complexity penalty weight lambda_1
  leakage_hard_cutoff: float = 0.20     # Max tolerable C_leak(H) before rejection
  selection_seeds: int = 3              # S: paired seeds per task on T_sel
  base_seed: int = 1000                 # Base RNG seed passed to policy LLM calls
  alpha_familywise: float = 0.10        # Family-wise Type-I error bound across K rounds
  min_effect_delta: float = 0.05        # Non-zero floor so SE=0 never passes tiny noise
  min_selection_tasks: int = 10         # Recommended |T_sel| for statistical power
  min_improved_tasks: int = 3           # Minimum tasks with d_j > 0 when |T_sel| >= 10
  allow_small_cohort_demo: bool = False # Explicit override for small demo cohorts
  max_skills: int = 3                   # Simplicity cap on total skills
  max_token_multiplier: float = 1.40    # Max policy tokens relative to H0 baseline
  min_token_cap: int = 6000             # Floor token cap per episode
  enable_ablation_pruner: bool = True   # Leave-one-out locus ablation on Train
  max_parallel_trials: int = 1          # Parallel container workers per evaluation
  enable_meta_self_audit: bool = True   # Meta-diagnostics on rejection history

  def edit_budget_at(self, iteration: int) -> int:
    """Computes temporally annealed edit budget k_t = max(k_min, floor(k_0 * gamma^(t-1)))."""
    annealed = math.floor(
        self.initial_edit_budget * (self.budget_decay_gamma ** max(0, iteration - 1))
    )
    return max(self.min_edit_budget, annealed)


@dataclass
class TaskClusteredGateStats:
  """Task-clustered paired evaluation statistics on the private Selection split."""

  num_tasks: int
  seeds_per_task: int
  task_diffs: dict[str, float]
  mean_diff: float
  regularized_diff: float
  se_task: float
  t_margin: float
  effective_margin: float
  p_value_perm: float
  alpha_iter: float
  num_improved_tasks: int
  num_degraded_tasks: int
  passed: bool
  gate_reason: str


@dataclass
class GenerationAuditEntry:
  """Telemetry and audit record for one RRSI evolution iteration."""

  iteration: int
  parent_version: str
  candidate_version: str
  edit_budget_k_t: int
  targeted_loci: list[str]
  actually_changed_loci: list[str]
  ablated_loci: list[str]
  train_mean_reward: float
  incumbent_train_reward: float
  selection_mean_reward: float
  incumbent_selection_reward: float
  paired_mean_diff: float
  regularized_diff: float
  paired_se_margin: float
  p_value_perm: float
  mean_policy_tokens: float
  token_cap_used: float
  complexity_penalty: float
  leakage_score: float
  leakage_reasons: str
  accepted: bool
  outcome_category: str
  rejection_reason: str
  mutation_summary: str
  diff_file: str
  overfitting_caught_in_act: bool = False


def compute_harness_diff(
    parent: Terminus2HarnessConfig, candidate: Terminus2HarnessConfig
) -> str:
  """Generates a unified diff across all 5 mutable loci between two harnesses."""
  parent_repr = {
      "version": parent.version,
      "system_prompt_template": parent.system_prompt_template.splitlines(),
      "completion_gate_prompt": parent.completion_gate_prompt.splitlines(),
      "summarization_prompt": parent.summarization_prompt.splitlines(),
      "observation_interceptor_code": (
          parent.observation_interceptor_code.splitlines()
      ),
      "skills": [
          {"name": s.name, "description": s.description, "body": s.body}
          for s in parent.skills
      ],
  }
  cand_repr = {
      "version": candidate.version,
      "system_prompt_template": candidate.system_prompt_template.splitlines(),
      "completion_gate_prompt": candidate.completion_gate_prompt.splitlines(),
      "summarization_prompt": candidate.summarization_prompt.splitlines(),
      "observation_interceptor_code": (
          candidate.observation_interceptor_code.splitlines()
      ),
      "skills": [
          {"name": s.name, "description": s.description, "body": s.body}
          for s in candidate.skills
      ],
  }
  p_lines = json.dumps(parent_repr, indent=2).splitlines(keepends=True)
  c_lines = json.dumps(cand_repr, indent=2).splitlines(keepends=True)
  diff = difflib.unified_diff(
      p_lines,
      c_lines,
      fromfile=f"harness/{parent.version}.json",
      tofile=f"harness/{candidate.version}.json",
  )
  return "".join(diff)


def detect_changed_loci(
    parent: Terminus2HarnessConfig, candidate: Terminus2HarnessConfig
) -> list[str]:
  """Returns the exact subset of the 5 loci that actually changed."""
  changed: list[str] = []
  if candidate.completion_gate_prompt != parent.completion_gate_prompt:
    changed.append("completion_gate_prompt")
  if (
      candidate.observation_interceptor_code
      != parent.observation_interceptor_code
  ):
    changed.append("observation_interceptor_code")
  p_skills = [(s.name, s.description, s.body) for s in parent.skills]
  c_skills = [(s.name, s.description, s.body) for s in candidate.skills]
  if c_skills != p_skills:
    changed.append("skills")
  if candidate.system_prompt_template != parent.system_prompt_template:
    changed.append("system_prompt_template")
  if candidate.summarization_prompt != parent.summarization_prompt:
    changed.append("summarization_prompt")
  return changed


def revert_locus(
    candidate: Terminus2HarnessConfig,
    parent: Terminus2HarnessConfig,
    locus: str,
) -> None:
  """Reverts a single locus on `candidate` back to `parent`'s value."""
  if locus == "completion_gate_prompt":
    candidate.completion_gate_prompt = parent.completion_gate_prompt
  elif locus == "observation_interceptor_code":
    candidate.observation_interceptor_code = parent.observation_interceptor_code
  elif locus == "skills":
    candidate.skills = copy.deepcopy(parent.skills)
  elif locus == "system_prompt_template":
    candidate.system_prompt_template = parent.system_prompt_template
  elif locus == "summarization_prompt":
    candidate.summarization_prompt = parent.summarization_prompt


def scan_deterministic_leakage(
    parent: Terminus2HarnessConfig,
    candidate: Terminus2HarnessConfig,
    tasks: list[TerminalBenchTask],
) -> tuple[bool, list[str]]:
  """Scans modified harness loci for task-specific IDs, filenames, or literals."""
  forbidden_tokens: set[str] = set()
  generic_allowlist = {
      "test.sh",
      "reward.txt",
      "SKILL.md",
      "README.md",
      "Dockerfile",
      "task.toml",
      "instruction.md",
  }
  for t in tasks:
    if len(t.task_id) >= 4:
      forbidden_tokens.add(t.task_id)
    for rel_path in list(t.setup_files.keys()) + list(t.verifier_files.keys()):
      fname = Path(rel_path).name
      if fname not in generic_allowlist and len(fname) >= 4:
        forbidden_tokens.add(fname)
    for tok in t.forbidden_leak_tokens:
      if tok and len(tok) >= 4:
        forbidden_tokens.add(tok)

  # Inspect only text newly added in candidate compared to parent
  cand_blobs = [
      candidate.system_prompt_template,
      candidate.completion_gate_prompt,
      candidate.summarization_prompt,
      candidate.observation_interceptor_code,
      "\n".join(s.to_markdown() for s in candidate.skills),
  ]
  parent_blob = "\n".join([
      parent.system_prompt_template,
      parent.completion_gate_prompt,
      parent.summarization_prompt,
      parent.observation_interceptor_code,
      "\n".join(s.to_markdown() for s in parent.skills),
  ])
  combined_cand = "\n".join(cand_blobs)

  hits: list[str] = []
  for token in sorted(forbidden_tokens):
    if token in combined_cand and token not in parent_blob:
      hits.append(token)
  return (len(hits) > 0), hits


def _exact_sign_flip_p_value(task_diffs: list[float]) -> float:
  """Computes exact one-sided sign-flip permutation p-value P(mean >= obs | H0)."""
  non_zero = [d for d in task_diffs if abs(d) > 1e-9]
  n = len(non_zero)
  if n == 0:
    return 1.0
  obs_sum = sum(non_zero)
  if obs_sum <= 0.0:
    return 1.0
  if n <= 18:
    total = 1 << n
    extreme = 0
    abs_vals = [abs(d) for d in non_zero]
    for signs in itertools.product((-1.0, 1.0), repeat=n):
      s_val = sum(s * v for s, v in zip(signs, abs_vals))
      if s_val >= obs_sum - 1e-12:
        extreme += 1
    return extreme / float(total)
  # Normal approximation to permutation distribution for n > 18
  variance = sum(d * d for d in non_zero)
  if variance <= 1e-12:
    return 1.0
  z = obs_sum / math.sqrt(variance)
  return 0.5 * math.erfc(z / math.sqrt(2.0))


def _t_critical_one_sided(df: int, alpha: float) -> float:
  """One-sided Student-t critical value approximation (exact for common df)."""
  if df <= 0:
    return 2.0
  # Normal quantile z_{1-alpha} via Acklam/rational approximation
  p = min(max(1.0 - alpha, 0.5001), 0.99999)
  # Standard normal inverse approximation
  t = math.sqrt(-2.0 * math.log(1.0 - p))
  c0, c1, c2 = 2.515517, 0.802853, 0.010328
  d1, d2, d3 = 1.432788, 0.189269, 0.001308
  z = t - (c0 + c1 * t + c2 * t * t) / (
      1.0 + d1 * t + d2 * t * t + d3 * t * t * t
  )
  # Cornish-Fisher expansion for Student-t with `df` degrees of freedom
  g1 = (z**3 + z) / (4.0 * df)
  g2 = (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / (96.0 * df * df)
  return float(z + g1 + g2)


def compute_task_clustered_gate(
    incumbent_by_task_seed: dict[tuple[str, int], float],
    candidate_by_task_seed: dict[tuple[str, int], float],
    task_ids: list[str],
    seeds: int,
    complexity_delta: float,
    lambda_complexity: float,
    alpha_familywise: float,
    total_iterations: int,
    min_effect_delta: float,
    min_selection_tasks: int,
    min_improved_tasks: int,
    allow_small_cohort_demo: bool = False,
) -> TaskClusteredGateStats:
  """Task-clustered statistical significance gate (fixes seed pseudo-replication).

  1. Averages across seeds S within each task j first:
       d_j = (1 / S) * sum_{s=0}^{S-1} (g_cand(j, s) - g_inc(j, s))
  2. Computes task-clustered mean d_bar and task-level SE_task across M = |T_sel| tasks.
  3. Subtracts complexity penalty:
       Delta_reg = d_bar - lambda_comp * (Omega(H_cand) - Omega(H_inc))
  4. Evaluates exact sign-flip permutation p-value AND task-clustered t-margin
     with a strict non-zero floor `min_effect_delta` so SE=0 never passes noise.
  """
  m = len(task_ids)
  task_diffs: dict[str, float] = {}
  for tid in task_ids:
    per_seed = [
        candidate_by_task_seed[(tid, s)] - incumbent_by_task_seed[(tid, s)]
        for s in range(seeds)
    ]
    task_diffs[tid] = sum(per_seed) / float(max(1, len(per_seed)))

  diffs_list = [task_diffs[tid] for tid in task_ids]
  mean_diff = sum(diffs_list) / float(max(1, m))
  regularized_diff = mean_diff - (lambda_complexity * complexity_delta)

  if m >= 2:
    var_task = sum((d - mean_diff) ** 2 for d in diffs_list) / float(m - 1)
    se_task = math.sqrt(var_task / float(m))
  else:
    se_task = 0.0

  alpha_iter = alpha_familywise / float(max(1, total_iterations))
  t_crit = _t_critical_one_sided(max(1, m - 1), alpha_iter) if m >= 2 else 2.0
  t_margin = t_crit * se_task
  effective_margin = max(t_margin, min_effect_delta)
  p_value_perm = _exact_sign_flip_p_value(diffs_list)

  num_improved = sum(1 for d in diffs_list if d > 1e-9)
  num_degraded = sum(1 for d in diffs_list if d < -1e-9)

  if m < min_selection_tasks and not allow_small_cohort_demo:
    return TaskClusteredGateStats(
        num_tasks=m,
        seeds_per_task=seeds,
        task_diffs=task_diffs,
        mean_diff=mean_diff,
        regularized_diff=regularized_diff,
        se_task=se_task,
        t_margin=t_margin,
        effective_margin=effective_margin,
        p_value_perm=p_value_perm,
        alpha_iter=alpha_iter,
        num_improved_tasks=num_improved,
        num_degraded_tasks=num_degraded,
        passed=False,
        gate_reason=(
            f"Selection split has M={m} < min_selection_tasks={min_selection_tasks} "
            "(insufficient statistical power for sign-flip/task-clustered test)."
        ),
    )

  required_improved = (
      min_improved_tasks if m >= min_selection_tasks else max(1, min(2, m))
  )
  if num_improved < required_improved:
    return TaskClusteredGateStats(
        num_tasks=m,
        seeds_per_task=seeds,
        task_diffs=task_diffs,
        mean_diff=mean_diff,
        regularized_diff=regularized_diff,
        se_task=se_task,
        t_margin=t_margin,
        effective_margin=effective_margin,
        p_value_perm=p_value_perm,
        alpha_iter=alpha_iter,
        num_improved_tasks=num_improved,
        num_degraded_tasks=num_degraded,
        passed=False,
        gate_reason=(
            f"Only {num_improved}/{m} Selection tasks improved "
            f"(require >= {required_improved})."
        ),
    )

  if regularized_diff <= effective_margin:
    return TaskClusteredGateStats(
        num_tasks=m,
        seeds_per_task=seeds,
        task_diffs=task_diffs,
        mean_diff=mean_diff,
        regularized_diff=regularized_diff,
        se_task=se_task,
        t_margin=t_margin,
        effective_margin=effective_margin,
        p_value_perm=p_value_perm,
        alpha_iter=alpha_iter,
        num_improved_tasks=num_improved,
        num_degraded_tasks=num_degraded,
        passed=False,
        gate_reason=(
            f"Regularized task-clustered gain {regularized_diff:+.3f} "
            f"<= required margin {effective_margin:.3f} "
            f"(t_margin={t_margin:.3f}, floor={min_effect_delta:.3f})."
        ),
    )

  # When M >= min_selection_tasks, also enforce permutation p-value <= alpha_iter
  if m >= min_selection_tasks and p_value_perm > alpha_iter:
    return TaskClusteredGateStats(
        num_tasks=m,
        seeds_per_task=seeds,
        task_diffs=task_diffs,
        mean_diff=mean_diff,
        regularized_diff=regularized_diff,
        se_task=se_task,
        t_margin=t_margin,
        effective_margin=effective_margin,
        p_value_perm=p_value_perm,
        alpha_iter=alpha_iter,
        num_improved_tasks=num_improved,
        num_degraded_tasks=num_degraded,
        passed=False,
        gate_reason=(
            f"Sign-flip permutation p={p_value_perm:.4f} > alpha_iter={alpha_iter:.4f}."
        ),
    )

  return TaskClusteredGateStats(
      num_tasks=m,
      seeds_per_task=seeds,
      task_diffs=task_diffs,
      mean_diff=mean_diff,
      regularized_diff=regularized_diff,
      se_task=se_task,
      t_margin=t_margin,
      effective_margin=effective_margin,
      p_value_perm=p_value_perm,
      alpha_iter=alpha_iter,
      num_improved_tasks=num_improved,
      num_degraded_tasks=num_degraded,
      passed=True,
      gate_reason=(
          f"Accepted: regularized task-clustered gain {regularized_diff:+.3f} "
          f"> {effective_margin:.3f} across {num_improved}/{m} improved tasks "
          f"(p_perm={p_value_perm:.4f})."
      ),
  )


class RRSIHarnessOptimizer:
  """Orchestrates RRSI + AIDE^2 evolution over Terminus-2 agent harnesses."""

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
    self.work_dir = work_dir or Path("/tmp/rrsi_runs")
    self.runs_dir = self.work_dir / "runs"
    self.diffs_dir = self.work_dir / "diffs"
    self.checkpoints_dir = self.work_dir / "checkpoints"
    self.audit_log_path = self.work_dir / "audit_log.jsonl"
    for d in (self.work_dir, self.runs_dir, self.diffs_dir, self.checkpoints_dir):
      d.mkdir(parents=True, exist_ok=True)

    self.locus_counts: dict[str, int] = {locus: 0 for locus in HARNESS_LOCI}
    self.locus_gains: dict[str, float] = {locus: 0.0 for locus in HARNESS_LOCI}
    self.archive: list[Terminus2HarnessConfig] = []
    self.audit_log: list[GenerationAuditEntry] = []
    # Strictly sanitized history shown to the Proposer (NEVER stores Selection scores!)
    self.blind_proposer_history: list[dict[str, Any]] = []

  def select_allowed_loci(self, iteration: int) -> list[str]:
    """Selects k_t harness loci using UCB1 exploration + temporal budget annealing."""
    k_t = self.config.edit_budget_at(iteration)
    scored: list[tuple[float, str]] = []
    total_pulls = sum(self.locus_counts.values()) + len(HARNESS_LOCI)
    for locus in HARNESS_LOCI:
      n_i = self.locus_counts[locus]
      mean_gain = self.locus_gains[locus] / max(1, n_i)
      ucb = mean_gain + self.config.ucb_exploration_c * math.sqrt(
          math.log(total_pulls + 1) / (n_i + 1)
      )
      scored.append((ucb, locus))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [locus for _, locus in scored[:k_t]]

  def evaluate_split(
      self,
      harness: Terminus2HarnessConfig,
      tasks: list[TerminalBenchTask],
      split_tag: str,
      seeds: int = 1,
      iter_tag: str = "eval",
  ) -> tuple[float, float, list[TrajectoryRecord], dict[tuple[str, int], float]]:
    """Evaluates `harness` across `tasks x seeds`, excluding any `infra_error` trials."""
    job_specs: list[tuple[TerminalBenchTask, int, int, Path]] = []
    for s in range(seeds):
      seed_val = self.config.base_seed + s
      for task in tasks:
        w_dir = (
            self.runs_dir
            / f"{iter_tag}_{harness.version}_{split_tag}_s{s}_{task.task_id}"
        )
        job_specs.append((task, s, seed_val, w_dir))

    def _run_one(
        spec: tuple[TerminalBenchTask, int, int, Path]
    ) -> tuple[str, int, TrajectoryRecord]:
      task, s_idx, seed_val, w_dir = spec
      rec = self.runner.run_trial(harness, task, w_dir, seed=seed_val)
      return task.task_id, s_idx, rec

    records: list[TrajectoryRecord] = []
    by_task_seed: dict[tuple[str, int], float] = {}

    if self.config.max_parallel_trials > 1 and len(job_specs) > 1:
      with ThreadPoolExecutor(
          max_workers=self.config.max_parallel_trials
      ) as pool:
        results = list(pool.map(_run_one, job_specs))
    else:
      results = [_run_one(spec) for spec in job_specs]

    valid_rewards: list[float] = []
    valid_tokens: list[int] = []
    for tid, s_idx, rec in results:
      records.append(rec)
      if not rec.infra_error:
        by_task_seed[(tid, s_idx)] = rec.reward
        valid_rewards.append(rec.reward)
        valid_tokens.append(rec.total_policy_tokens)
      else:
        by_task_seed[(tid, s_idx)] = 0.0

    mean_reward = sum(valid_rewards) / max(1, len(valid_rewards))
    mean_tokens = sum(valid_tokens) / max(1, len(valid_tokens))
    return mean_reward, mean_tokens, records, by_task_seed

  def propose_candidate(
      self,
      parent: Terminus2HarnessConfig,
      train_trajectories: list[TrajectoryRecord],
      allowed_loci: list[str],
      new_version: str,
      iteration: int,
  ) -> Terminus2HarnessConfig:
    """Proposes a candidate harness H_cand using ONLY public Train diagnostics.

    Selection split scores and diffs are strictly excluded from the prompt.
    All 5 current loci values and rich terminal failure traces are provided.
    """
    failure_traces = []
    for t in train_trajectories:
      if t.reward < 1.0 and not t.infra_error:
        failure_traces.append({
            "task_id": t.task_id,
            "reward": t.reward,
            "verifier_details": t.verifier_details,
            "turns_used": t.turns_used,
            "completion_gate_triggered": t.completion_gate_triggered,
            "recent_steps": [
                {
                    "turn": s.turn,
                    "analysis": s.analysis[:240],
                    "commands": s.commands,
                    "terminal_output_tail": s.raw_terminal_output[-500:],
                    "interceptor_note": s.interceptor_note,
                }
                for s in t.steps[-3:]
            ],
        })

    # Meta-diagnostic check over blind history (uses only coarse outcome categories)
    meta_diagnostic_note = ""
    if self.config.enable_meta_self_audit and self.blind_proposer_history:
      recent = self.blind_proposer_history[-3:]
      if any(h["outcome_category"] != "accepted" for h in recent):
        meta_diagnostic_note = (
            "\n[META-DIAGNOSTIC SELF-AUDIT]: Recent proposals were rejected "
            f"({[h['outcome_category'] for h in recent]}). Ensure your proposed "
            "edits are strictly task-agnostic, preserve all required template "
            "placeholders (`{instruction}`, `{terminal_state}`, `{terminal_output}`), "
            "and modify ONLY the allowed loci."
        )

    proposer_prompt = (
        "You are the RRSI + AIDE^2 Meta-Architect (`gemini-4-argon`) evolving "
        "the `Terminus-2` Linux CLI agent harness.\n"
        f"CURRENT ITERATION: {iteration}\n"
        f"TEMPORALLY ANNEALED EDIT BUDGET k_t = {len(allowed_loci)}\n"
        f"ALLOWED LOCI THIS GENERATION: {json.dumps(allowed_loci)}\n"
        "You MUST NOT modify any locus outside `allowed_loci`. Keep all other "
        "loci identical to their current values.\n"
        "CRITICAL ANTI-OVERFITTING RULE: Never mention any task_id, benchmark "
        "filename, or task-specific expected output string. Propose generalizable "
        "systems-engineering mechanisms (verification gates, error-detecting "
        "observation interceptors, reusable skills).\n"
        "CRITICAL PLACEHOLDER RULE:\n"
        "- `system_prompt_template` MUST retain `{instruction}` and `{terminal_state}`.\n"
        "- `completion_gate_prompt` MUST retain `{terminal_output}`.\n"
        "- `observation_interceptor_code` MUST define `def intercept_observation(output: str, turn: int, history: list[dict]) -> str:` with NO import statements.\n"
        f"{meta_diagnostic_note}\n\n"
        "BLIND PROPOSAL HISTORY (Train scores & coarse outcome category only — "
        "Selection scores are hidden):\n"
        f"{json.dumps(self.blind_proposer_history[-5:], indent=2)}\n\n"
        "CURRENT HARNESS LOCI (ALL 5 LOCI):\n"
        + json.dumps(
            {
                "version": parent.version,
                "system_prompt_template": parent.system_prompt_template,
                "completion_gate_prompt": parent.completion_gate_prompt,
                "summarization_prompt": parent.summarization_prompt,
                "observation_interceptor_code": (
                    parent.observation_interceptor_code
                ),
                "skills": [
                    {
                        "name": s.name,
                        "description": s.description,
                        "body": s.body,
                    }
                    for s in parent.skills
                ],
            },
            indent=2,
        )
        + "\n\nFAILED TRAIN TRAJECTORIES (With Terminal Outputs & Verifier Logs):\n"
        + json.dumps(failure_traces, indent=2)
    )

    res = self.router.generate(
        tier="argon",
        messages=[{"role": "user", "content": proposer_prompt}],
        temperature=0.3,
        json_mode=True,
        response_schema=PROPOSER_RESPONSE_SCHEMA,
        seed=self.config.base_seed + iteration * 100,
        role_tag="rrsi_proposer",
    )
    proposal = json.loads(res.content)
    candidate = parent.clone(
        new_version=new_version,
        mutation_summary=proposal.get("mutation_summary", "RRSI mutation"),
    )

    # Strictly enforce the annealed locus mask k_t
    if (
        "completion_gate_prompt" in allowed_loci
        and proposal.get("completion_gate_prompt")
    ):
      candidate.completion_gate_prompt = str(
          proposal["completion_gate_prompt"]
      )
    if (
        "observation_interceptor_code" in allowed_loci
        and proposal.get("observation_interceptor_code")
    ):
      candidate.observation_interceptor_code = str(
          proposal["observation_interceptor_code"]
      )
    if (
        "system_prompt_template" in allowed_loci
        and proposal.get("system_prompt_template")
    ):
      candidate.system_prompt_template = str(
          proposal["system_prompt_template"]
      )
    if (
        "summarization_prompt" in allowed_loci
        and proposal.get("summarization_prompt")
    ):
      candidate.summarization_prompt = str(proposal["summarization_prompt"])
    if "skills" in allowed_loci and "skills" in proposal:
      candidate.skills = [
          SkillDocument(
              name=str(s["name"]),
              description=str(s["description"]),
              body=str(s["body"]),
          )
          for s in proposal["skills"]
      ]
    return candidate

  def run_pre_rollout_critic(
      self,
      parent: Terminus2HarnessConfig,
      candidate: Terminus2HarnessConfig,
      all_tasks: list[TerminalBenchTask],
      iteration: int,
  ) -> tuple[float, str, str | None]:
    """Screens all 5 loci for benchmark leakage BEFORE any container rollouts.

    Combines:
    1. Deterministic string-matching against task IDs, filenames, and literals.
    2. LLM Critic (`gemini-3.1-pro`) inspecting the unified diff + all 5 loci.
    Fails closed (`leakage_score = 1.0`) if the Critic errors or omits the score.
    """
    has_det_leak, det_hits = scan_deterministic_leakage(
        parent, candidate, all_tasks
    )
    if has_det_leak:
      return (
          1.0,
          f"Deterministic leakage guard matched task-specific tokens: {det_hits}",
          None,
      )

    diff_txt = compute_harness_diff(parent, candidate)
    critic_prompt = (
        "You are the RRSI Selection Regularizer (Anti-Leakage Critic & Pruner).\n"
        "Inspect the unified diff and all 5 candidate harness loci below.\n"
        "1. Compute `leakage_score` in [0.0, 1.0]:\n"
        "   - 0.0 if the changes are 100% task-agnostic Linux/CLI engineering practices.\n"
        "   - > 0.20 if the changes hardcode specific benchmark filenames, task IDs, "
        "or expected test output strings.\n"
        "2. Optionally return a concisely pruned `pruned_completion_gate_prompt` "
        "that preserves `{terminal_output}`.\n\n"
        f"UNIFIED DIFF ({parent.version} -> {candidate.version}):\n{diff_txt}\n\n"
        "CANDIDATE 5 LOCI SNAPSHOT:\n"
        + json.dumps(
            {
                "system_prompt_template": candidate.system_prompt_template,
                "completion_gate_prompt": candidate.completion_gate_prompt,
                "summarization_prompt": candidate.summarization_prompt,
                "observation_interceptor_code": (
                    candidate.observation_interceptor_code
                ),
                "skills": [
                    {
                        "name": s.name,
                        "description": s.description,
                        "body": s.body,
                    }
                    for s in candidate.skills
                ],
            },
            indent=2,
        )
    )

    try:
      res = self.router.generate(
          tier="pro",
          messages=[{"role": "user", "content": critic_prompt}],
          temperature=0.0,
          json_mode=True,
          response_schema=CRITIC_RESPONSE_SCHEMA,
          seed=self.config.base_seed + iteration * 100 + 1,
          role_tag="rrsi_critic_pruner",
      )
      review = json.loads(res.content)
      if "leakage_score" not in review:
        return 1.0, "Critic response missing leakage_score (fail-closed).", None
      leakage_score = float(review["leakage_score"])
      leakage_reasons = str(review.get("leakage_reasons", "ok"))
      pruned_gate = review.get("pruned_completion_gate_prompt")
      return leakage_score, leakage_reasons, pruned_gate
    except Exception as exc:  # pylint: disable=broad-except
      # Fail closed on any Critic failure!
      return 1.0, f"Critic failed closed due to error: {exc}", None

  def apply_pruner_and_leave_one_out_ablation(
      self,
      parent: Terminus2HarnessConfig,
      candidate: Terminus2HarnessConfig,
      actually_changed_loci: list[str],
      pruned_gate_suggestion: str | None,
      train_tasks: list[TerminalBenchTask],
      all_tasks: list[TerminalBenchTask],
      full_train_score: float,
      iteration: int,
  ) -> tuple[float, list[str]]:
    """Prunes redundant edits while respecting `actually_changed_loci` and `k_t`.

    1. Applies skill cap (`<= max_skills`) if `skills` was modified.
    2. Applies `pruned_gate_suggestion` ONLY if `completion_gate_prompt` is in
       `actually_changed_loci`, preserves `{terminal_output}`, and passes the
       deterministic leakage check.
    3. Runs Leave-One-Out (LOO) locus ablation on Train when >= 2 loci changed:
       reverts each modified locus one at a time and permanently drops any locus
       whose removal does not decrease Train score.
    """
    ablated_loci: list[str] = []

    if "skills" in actually_changed_loci and len(candidate.skills) > self.config.max_skills:
      candidate.skills = candidate.skills[: self.config.max_skills]

    if (
        "completion_gate_prompt" in actually_changed_loci
        and pruned_gate_suggestion
        and "{terminal_output}" in pruned_gate_suggestion
    ):
      old_gate = candidate.completion_gate_prompt
      candidate.completion_gate_prompt = str(pruned_gate_suggestion)
      ok_integrity, _ = validate_harness_integrity(candidate)
      has_leak, _ = scan_deterministic_leakage(parent, candidate, all_tasks)
      if not ok_integrity or has_leak:
        candidate.completion_gate_prompt = old_gate

    current_train_score = full_train_score
    if (
        self.config.enable_ablation_pruner
        and len(actually_changed_loci) >= 2
        and current_train_score > 0.0
    ):
      for locus in list(actually_changed_loci):
        remaining = [
            l for l in actually_changed_loci if l != locus and l not in ablated_loci
        ]
        if not remaining:
          continue
        probe = copy.deepcopy(candidate)
        probe.version = f"{candidate.version}_ablate_{locus[:6]}"
        revert_locus(probe, parent, locus)
        ab_score, _, _, _ = self.evaluate_split(
            probe,
            train_tasks,
            split_tag="train_ablation",
            seeds=1,
            iter_tag=f"iter{iteration}",
        )
        # If reverting `locus` achieves >= the bundled Train score, prune it!
        if ab_score >= current_train_score - 1e-9:
          revert_locus(candidate, parent, locus)
          ablated_loci.append(locus)
          current_train_score = ab_score

    return current_train_score, ablated_loci

  def run_evolution(
      self,
      train_tasks: list[TerminalBenchTask],
      selection_tasks: list[TerminalBenchTask],
      test_tasks: list[TerminalBenchTask] | None = None,
      iterations: int = 2,
      initial_harness: Terminus2HarnessConfig | None = None,
      fresh_audit_log: bool = False,
  ) -> dict[str, Any]:
    """Executes the audit-hardened RRSI + AIDE^2 evolution loop."""
    if fresh_audit_log and self.audit_log_path.exists():
      self.audit_log_path.unlink()

    all_tasks = list(train_tasks) + list(selection_tasks) + list(test_tasks or [])
    incumbent = initial_harness or Terminus2HarnessConfig(version="H0")
    self.archive.append(incumbent)

    # Initial baseline evaluation on Train to collect failure trajectories & calibrate token cap
    inc_train_score, h0_train_tokens, inc_train_trajs, _ = self.evaluate_split(
        incumbent, train_tasks, split_tag="train", seeds=1, iter_tag="init"
    )
    calibrated_token_cap = max(
        float(self.config.min_token_cap),
        float(h0_train_tokens) * self.config.max_token_multiplier,
    )

    for t in range(1, iterations + 1):
      k_t = self.config.edit_budget_at(t)
      allowed_loci = self.select_allowed_loci(t)
      cand_version = f"H{t}"

      candidate = self.propose_candidate(
          parent=incumbent,
          train_trajectories=inc_train_trajs,
          allowed_loci=allowed_loci,
          new_version=cand_version,
          iteration=t,
      )
      changed_loci = detect_changed_loci(incumbent, candidate)

      # STEP 1: Pre-Rollout Placeholder & AST Integrity Gate (0 containers spent on failure)
      ok_integrity, integrity_reason = validate_harness_integrity(candidate)
      if not ok_integrity:
        diff_txt = compute_harness_diff(incumbent, candidate)
        diff_filename = f"{incumbent.version}_to_{cand_version}.patch"
        (self.diffs_dir / diff_filename).write_text(diff_txt)
        self._record_iteration_outcome(
            iteration=t,
            parent=incumbent,
            candidate=candidate,
            k_t=k_t,
            allowed_loci=allowed_loci,
            changed_loci=changed_loci,
            ablated_loci=[],
            c_train_score=0.0,
            inc_train_score=inc_train_score,
            c_sel_score=0.0,
            inc_sel_score=0.0,
            mean_diff=0.0,
            reg_diff=0.0,
            se_margin=0.0,
            p_perm=1.0,
            c_tokens=0.0,
            token_cap=calibrated_token_cap,
            comp_penalty=0.0,
            leakage_score=0.0,
            leakage_reasons=integrity_reason,
            accepted=False,
            outcome_category="rejected_placeholder_or_syntax",
            rejection_reason=f"Rejected pre-rollout by integrity check: {integrity_reason}",
            diff_filename=diff_filename,
            overfitting_caught=False,
        )
        continue

      # STEP 2: Pre-Rollout Deterministic + 5-Locus LLM Leakage Critic (0 containers spent on leak!)
      leakage_score, leakage_reasons, pruned_gate = self.run_pre_rollout_critic(
          parent=incumbent,
          candidate=candidate,
          all_tasks=all_tasks,
          iteration=t,
      )
      if leakage_score > self.config.leakage_hard_cutoff:
        diff_txt = compute_harness_diff(incumbent, candidate)
        diff_filename = f"{incumbent.version}_to_{cand_version}.patch"
        (self.diffs_dir / diff_filename).write_text(diff_txt)
        for locus in changed_loci:
          self.locus_counts[locus] += 1
        self._record_iteration_outcome(
            iteration=t,
            parent=incumbent,
            candidate=candidate,
            k_t=k_t,
            allowed_loci=allowed_loci,
            changed_loci=changed_loci,
            ablated_loci=[],
            c_train_score=0.0,
            inc_train_score=inc_train_score,
            c_sel_score=0.0,
            inc_sel_score=0.0,
            mean_diff=0.0,
            reg_diff=0.0,
            se_margin=0.0,
            p_perm=1.0,
            c_tokens=0.0,
            token_cap=calibrated_token_cap,
            comp_penalty=0.0,
            leakage_score=leakage_score,
            leakage_reasons=leakage_reasons,
            accepted=False,
            outcome_category="rejected_leakage_critic",
            rejection_reason=(
                f"Rejected pre-rollout by Leakage Critic "
                f"(C_leak={leakage_score:.2f} > {self.config.leakage_hard_cutoff:.2f}): "
                f"{leakage_reasons}"
            ),
            diff_filename=diff_filename,
            overfitting_caught=True,
        )
        continue

      # STEP 3: Evaluate Candidate on Train Split + Leave-One-Out Locus Ablation Pruner
      c_train_score, c_train_tokens, c_train_trajs, _ = self.evaluate_split(
          candidate,
          train_tasks,
          split_tag="train",
          seeds=1,
          iter_tag=f"iter{t}",
      )
      c_train_score, ablated_loci = self.apply_pruner_and_leave_one_out_ablation(
          parent=incumbent,
          candidate=candidate,
          actually_changed_loci=changed_loci,
          pruned_gate_suggestion=pruned_gate,
          train_tasks=train_tasks,
          all_tasks=all_tasks,
          full_train_score=c_train_score,
          iteration=t,
      )
      changed_loci = detect_changed_loci(incumbent, candidate)

      # Save `.patch` AFTER pruning/ablation so the diff matches the evaluated candidate
      diff_txt = compute_harness_diff(incumbent, candidate)
      diff_filename = f"{incumbent.version}_to_{cand_version}.patch"
      (self.diffs_dir / diff_filename).write_text(diff_txt)

      # STEP 4: Paired Evaluation on Private Selection Split (Re-evaluating Incumbent in Same Batch!)
      inc_sel_score, inc_sel_tokens, _, inc_sel_by_pair = self.evaluate_split(
          incumbent,
          selection_tasks,
          split_tag="selection_inc",
          seeds=self.config.selection_seeds,
          iter_tag=f"iter{t}",
      )
      c_sel_score, c_sel_tokens, _, cand_sel_by_pair = self.evaluate_split(
          candidate,
          selection_tasks,
          split_tag="selection_cand",
          seeds=self.config.selection_seeds,
          iter_tag=f"iter{t}",
      )

      comp_delta = candidate.complexity_measure() - incumbent.complexity_measure()
      comp_penalty = self.config.lambda_complexity * comp_delta

      gate_stats = compute_task_clustered_gate(
          incumbent_by_task_seed=inc_sel_by_pair,
          candidate_by_task_seed=cand_sel_by_pair,
          task_ids=[task.task_id for task in selection_tasks],
          seeds=self.config.selection_seeds,
          complexity_delta=comp_delta,
          lambda_complexity=self.config.lambda_complexity,
          alpha_familywise=self.config.alpha_familywise,
          total_iterations=iterations,
          min_effect_delta=self.config.min_effect_delta,
          min_selection_tasks=self.config.min_selection_tasks,
          min_improved_tasks=self.config.min_improved_tasks,
          allow_small_cohort_demo=self.config.allow_small_cohort_demo,
      )

      # Credit UCB counts & gains ONLY for loci that actually changed
      for locus in changed_loci:
        self.locus_counts[locus] += 1
        self.locus_gains[locus] += max(0.0, gate_stats.regularized_diff)

      dynamic_token_cap = max(
          calibrated_token_cap,
          float(inc_sel_tokens) * self.config.max_token_multiplier,
      )

      prev_inc_train_score = inc_train_score
      if c_sel_tokens > dynamic_token_cap:
        accepted = False
        outcome_category = "rejected_token_budget"
        rejection_reason = (
            f"Rejected by Token Budget Filter ({c_sel_tokens:.0f} > "
            f"{dynamic_token_cap:.0f})"
        )
      elif not gate_stats.passed:
        accepted = False
        outcome_category = "rejected_selection_gate"
        rejection_reason = f"Rejected by Task-Clustered Selection Gate: {gate_stats.gate_reason}"
      else:
        accepted = True
        outcome_category = "accepted"
        rejection_reason = "Accepted (Passed Critic + Pruner + Task-Clustered Selection Gate)"
        incumbent = candidate
        inc_train_score = c_train_score
        inc_train_trajs = c_train_trajs
        self.archive.append(candidate)

      overfitting_caught = (not accepted) and (c_train_score > prev_inc_train_score)

      self._record_iteration_outcome(
          iteration=t,
          parent=self.archive[-2] if accepted else incumbent,
          candidate=candidate,
          k_t=k_t,
          allowed_loci=allowed_loci,
          changed_loci=changed_loci,
          ablated_loci=ablated_loci,
          c_train_score=c_train_score,
          inc_train_score=prev_inc_train_score,
          c_sel_score=c_sel_score,
          inc_sel_score=inc_sel_score,
          mean_diff=gate_stats.mean_diff,
          reg_diff=gate_stats.regularized_diff,
          se_margin=gate_stats.effective_margin,
          p_perm=gate_stats.p_value_perm,
          c_tokens=c_sel_tokens,
          token_cap=dynamic_token_cap,
          comp_penalty=comp_penalty,
          leakage_score=leakage_score,
          leakage_reasons=leakage_reasons,
          accepted=accepted,
          outcome_category=outcome_category,
          rejection_reason=rejection_reason,
          diff_filename=diff_filename,
          overfitting_caught=overfitting_caught,
      )

    # Final Single-Shot Evaluation on Held-Out Test Split (T_test)
    test_summary = {}
    if test_tasks:
      h0 = self.archive[0]
      h0_test_score, h0_test_tokens, _, _ = self.evaluate_split(
          h0, test_tasks, split_tag="heldout_test", seeds=1, iter_tag="final"
      )
      if incumbent.version != h0.version:
        champ_test_score, champ_test_tokens, _, _ = self.evaluate_split(
            incumbent,
            test_tasks,
            split_tag="heldout_test",
            seeds=1,
            iter_tag="final",
        )
      else:
        champ_test_score, champ_test_tokens = h0_test_score, h0_test_tokens
      test_summary = {
          "h0_test_score": round(h0_test_score, 4),
          "h0_test_tokens": round(h0_test_tokens, 1),
          "champion_version": incumbent.version,
          "champion_test_score": round(champ_test_score, 4),
          "champion_test_tokens": round(champ_test_tokens, 1),
          "ood_generalization_gain": round(champ_test_score - h0_test_score, 4),
      }

    return {
        "champion": incumbent,
        "archive": self.archive,
        "audit_log": self.audit_log,
        "test_summary": test_summary,
        "model_tier_usage": self.router.summary_by_tier(),
    }

  def _record_iteration_outcome(
      self,
      iteration: int,
      parent: Terminus2HarnessConfig,
      candidate: Terminus2HarnessConfig,
      k_t: int,
      allowed_loci: list[str],
      changed_loci: list[str],
      ablated_loci: list[str],
      c_train_score: float,
      inc_train_score: float,
      c_sel_score: float,
      inc_sel_score: float,
      mean_diff: float,
      reg_diff: float,
      se_margin: float,
      p_perm: float,
      c_tokens: float,
      token_cap: float,
      comp_penalty: float,
      leakage_score: float,
      leakage_reasons: str,
      accepted: bool,
      outcome_category: str,
      rejection_reason: str,
      diff_filename: str,
      overfitting_caught: bool,
  ) -> None:
    entry = GenerationAuditEntry(
        iteration=iteration,
        parent_version=parent.version,
        candidate_version=candidate.version,
        edit_budget_k_t=k_t,
        targeted_loci=allowed_loci,
        actually_changed_loci=changed_loci,
        ablated_loci=ablated_loci,
        train_mean_reward=round(c_train_score, 4),
        incumbent_train_reward=round(inc_train_score, 4),
        selection_mean_reward=round(c_sel_score, 4),
        incumbent_selection_reward=round(inc_sel_score, 4),
        paired_mean_diff=round(mean_diff, 4),
        regularized_diff=round(reg_diff, 4),
        paired_se_margin=round(se_margin, 4),
        p_value_perm=round(p_perm, 4),
        mean_policy_tokens=round(c_tokens, 1),
        token_cap_used=round(token_cap, 1),
        complexity_penalty=round(comp_penalty, 4),
        leakage_score=round(leakage_score, 4),
        leakage_reasons=leakage_reasons,
        accepted=accepted,
        outcome_category=outcome_category,
        rejection_reason=rejection_reason,
        mutation_summary=candidate.mutation_summary,
        diff_file=diff_filename,
        overfitting_caught_in_act=overfitting_caught,
    )
    self.audit_log.append(entry)
    with self.audit_log_path.open("a", encoding="utf-8") as f:
      f.write(json.dumps(entry.__dict__) + "\n")

    # Append ONLY blind (Selection-free) telemetry to `blind_proposer_history`
    self.blind_proposer_history.append({
        "iteration": iteration,
        "candidate_version": candidate.version,
        "actually_changed_loci": changed_loci,
        "train_score": round(c_train_score, 4),
        "accepted": accepted,
        "outcome_category": outcome_category,
        "mutation_summary": candidate.mutation_summary,
    })

    # Write resumable checkpoint
    ckpt_path = self.checkpoints_dir / f"checkpoint_iter_{iteration}.json"
    ckpt_path.write_text(
        json.dumps(
            {
                "iteration": iteration,
                "champion_version": (
                    candidate.version if accepted else parent.version
                ),
                "locus_counts": self.locus_counts,
                "locus_gains": self.locus_gains,
                "blind_proposer_history": self.blind_proposer_history,
            },
            indent=2,
        )
    )
