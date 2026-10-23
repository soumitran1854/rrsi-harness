"""Command-Line Entrypoint (`rrsi-run` / `python -m rrsi_exp.cli`).

Supports three execution modes:
1. `--mode demo`   : Runs the 2-iteration RRSI + AIDE^2 evolution workflow on the
                     5-task cohort (live Gemini API if `GEMINI_API_KEY` is set,
                     or deterministic offline smoke-test responder otherwise).
2. `--mode pilot`  : Runs the Calibration Pilot recommended by Opus 5.5 — evaluates
                     baseline H0 across tasks x S seeds to measure per-task score
                     variance, calibrate token caps, and estimate required |T_sel|.
3. `--mode evolve` : Runs multi-iteration evolution enforcing full Selection split
                     statistical power (`min_selection_tasks`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any
import zipfile

from rrsi_exp.benchmark_tasks import (
    SimulatedTieredGeminiResponder,
    build_three_split_benchmark,
)
from rrsi_exp.denigma_zip_exporter import export_denigma_task_zip
from rrsi_exp.gemini_tiered_client import GeminiModelConfig, GeminiTieredRouter
from rrsi_exp.rrsi_optimizer import (
    HARNESS_LOCI,
    RRSIHarnessOptimizer,
    RRSIRegularizationConfig,
)
from rrsi_exp.terminus2_local_harness import (
    Terminus2HarnessConfig,
    Terminus2LocalRunner,
    cleanup_stale_containers,
)


def run_calibration_pilot(
    optimizer: RRSIHarnessOptimizer,
    tasks: list[Any],
    seeds: int = 5,
) -> dict[str, Any]:
  """Executes H0 calibration pilot across tasks x seeds to size the Selection split."""
  h0 = Terminus2HarnessConfig(version="H0")
  mean_reward, mean_tokens, _, by_pair = optimizer.evaluate_split(
      h0, tasks, split_tag="pilot", seeds=seeds, iter_tag="pilot"
  )
  per_task_means: dict[str, float] = {}
  per_task_stds: dict[str, float] = {}
  for t in tasks:
    vals = [by_pair[(t.task_id, s)] for s in range(seeds)]
    m_val = sum(vals) / float(len(vals))
    var_val = (
        sum((v - m_val) ** 2 for v in vals) / float(len(vals) - 1)
        if len(vals) >= 2
        else 0.0
    )
    per_task_means[t.task_id] = round(m_val, 4)
    per_task_stds[t.task_id] = round(math.sqrt(var_val), 4)

  task_means_list = list(per_task_means.values())
  between_task_std = (
      math.sqrt(
          sum((x - mean_reward) ** 2 for x in task_means_list)
          / float(len(task_means_list) - 1)
      )
      if len(task_means_list) >= 2
      else 0.35
  )
  eff_sigma = max(0.20, between_task_std)
  # Sample size formula n ~= ((z_{1-alpha} + z_{1-beta}) * sigma / delta)^2
  n_for_10pp = math.ceil(((1.96 + 0.84) * eff_sigma / 0.10) ** 2)
  n_for_20pp = math.ceil(((1.96 + 0.84) * eff_sigma / 0.20) ** 2)

  return {
      "pilot_tasks": len(tasks),
      "seeds_per_task": seeds,
      "h0_mean_reward": round(mean_reward, 4),
      "h0_mean_tokens": round(mean_tokens, 1),
      "recommended_token_cap": round(max(6000.0, mean_tokens * 1.40), 1),
      "per_task_mean_reward": per_task_means,
      "per_task_seed_std": per_task_stds,
      "between_task_std": round(between_task_std, 4),
      "recommended_selection_tasks_for_10pp_gain": n_for_10pp,
      "recommended_selection_tasks_for_20pp_gain": n_for_20pp,
  }


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
      description="RRSI + AIDE^2 Terminus-2 Harness Optimizer CLI"
  )
  parser.add_argument(
      "--mode",
      choices=("demo", "pilot", "evolve"),
      default="demo",
      help="Execution mode: demo (2-iter workflow), pilot (H0 sizing), evolve (production).",
  )
  parser.add_argument(
      "--iterations",
      type=int,
      default=2,
      help="Number of RRSI evolution iterations K.",
  )
  parser.add_argument(
      "--seeds",
      type=int,
      default=3,
      help="Number of paired seeds S per Selection task.",
  )
  parser.add_argument(
      "--work-dir",
      type=Path,
      default=Path.cwd(),
      help="Directory for runs/, diffs/, exports/, checkpoints/, and audit_log.jsonl.",
  )
  parser.add_argument(
      "--allow-host-fallback",
      action="store_true",
      help="Allow local tmux fallback if Docker daemon is unavailable (for unit tests).",
  )
  parser.add_argument(
      "--fresh",
      action="store_true",
      default=True,
      help="Start a fresh audit_log.jsonl for this run.",
  )
  args = parser.parse_args(argv)

  work_dir = args.work_dir.resolve()
  train_tasks, selection_tasks, test_tasks = build_three_split_benchmark()

  has_live_key = bool(os.environ.get("GEMINI_API_KEY"))
  sim = None if has_live_key else SimulatedTieredGeminiResponder()
  router = GeminiTieredRouter(
      config=GeminiModelConfig(),
      simulated_responder=sim,
  )
  runner = Terminus2LocalRunner(
      router=router,
      policy_tier="flash",
      use_docker=True,
      require_docker=not args.allow_host_fallback,
      allow_host_fallback=args.allow_host_fallback,
  )
  if runner.use_docker:
    cleanup_stale_containers(mode=runner.docker_mode)

  config = RRSIRegularizationConfig(
      initial_edit_budget=3,
      min_edit_budget=1,
      budget_decay_gamma=0.85,
      selection_seeds=args.seeds,
      allow_small_cohort_demo=(args.mode == "demo"),
  )
  optimizer = RRSIHarnessOptimizer(
      router=router,
      runner=runner,
      config=config,
      work_dir=work_dir,
  )

  runtime_backend = (
      f"Docker Container ({runner.docker_image} via {runner.docker_mode}, non-root UID={os.getuid()})"
      if runner.use_docker
      else "Host Fallback /usr/bin/tmux (unit-test mode)"
  )
  api_mode_banner = (
      "LIVE GEMINI REST API (`x-goog-api-key` header + `usageMetadata`)"
      if has_live_key
      else "OFFLINE DETERMINISTIC SMOKE-TEST FIXTURE (`SimulatedTieredGeminiResponder`)"
  )

  print("=" * 78)
  print(" RRSI (arXiv:2609.24972) + AIDE^2 (arXiv:2609.26457) Terminus-2 Optimizer")
  print(f" Execution Mode  : {args.mode.upper()}")
  print(f" Runtime Backend : {runtime_backend}")
  print(f" LLM API Mode    : {api_mode_banner}")
  print(
      f" Split Sizes     : |T_train|={len(train_tasks)}, |T_sel|={len(selection_tasks)} "
      f"(S={config.selection_seeds} seeds), |T_test|={len(test_tasks)}"
  )
  print("=" * 78)

  if args.mode == "pilot":
    all_cohort = train_tasks + selection_tasks + test_tasks
    pilot_report = run_calibration_pilot(
        optimizer, all_cohort, seeds=args.seeds
    )
    print(json.dumps(pilot_report, indent=2))
    (work_dir / "pilot_calibration.json").write_text(
        json.dumps(pilot_report, indent=2)
    )
    return 0

  results = optimizer.run_evolution(
      train_tasks=train_tasks,
      selection_tasks=selection_tasks,
      test_tasks=test_tasks,
      iterations=args.iterations,
      fresh_audit_log=args.fresh,
  )

  for entry in results["audit_log"]:
    status = (
        "ACCEPTED"
        if entry.accepted
        else f"REJECTED [{entry.outcome_category}] ({entry.rejection_reason})"
    )
    overfit_flag = (
        " [OVERFITTING CAUGHT PRE-ROLLOUT!]"
        if entry.overfitting_caught_in_act
        else ""
    )
    print(
        f"\n[Iter {entry.iteration}] {entry.parent_version} -> "
        f"{entry.candidate_version}: {status}{overfit_flag}"
    )
    print(
        f"  Annealed Budget k_t={entry.edit_budget_k_t} | "
        f"Allowed={entry.targeted_loci} | Changed={entry.actually_changed_loci} | "
        f"Ablated={entry.ablated_loci} | Diff={entry.diff_file}"
    )
    print(
        f"  Train Score (Public)     : {entry.incumbent_train_reward:.2f} -> "
        f"{entry.train_mean_reward:.2f}"
    )
    print(
        f"  Selection Score (Private): {entry.incumbent_selection_reward:.2f} -> "
        f"{entry.selection_mean_reward:.2f} "
        f"(Task-Clustered Diff={entry.paired_mean_diff:+.3f}, "
        f"RegDiff={entry.regularized_diff:+.3f}, "
        f"Margin={entry.paired_se_margin:.3f}, p_perm={entry.p_value_perm:.4f})"
    )
    print(
        f"  Critic Leakage C_leak    : {entry.leakage_score:.2f} | "
        f"Mean Policy Tokens={entry.mean_policy_tokens:.0f} "
        f"(Cap={entry.token_cap_used:.0f})"
    )
    print(f"  Mutation Summary         : {entry.mutation_summary}")

  ts = results["test_summary"]
  if ts:
    print("\n" + "=" * 78)
    print(
        " Final Held-Out Test Split (Out-of-Distribution Check - Never Touched During Evolution)"
    )
    print(f"  Baseline H0 Test Score      : {ts['h0_test_score']:.2f}")
    print(
        f"  Champion {ts['champion_version']} Test Score      : "
        f"{ts['champion_test_score']:.2f} "
        f"(OOD Gain: {ts['ood_generalization_gain']:+.2f})"
    )
    print("=" * 78)

  # Export Held-Out Test task (`sqlite_etl_repair`) with Champion Harness
  champion = results["champion"]
  export_task = test_tasks[0]
  zip_out = (
      work_dir
      / "exports"
      / f"denigma_{export_task.task_id}_{champion.version}.zip"
  )
  export_denigma_task_zip(
      harness=champion,
      task=export_task,
      output_zip_path=zip_out,
  )
  with zipfile.ZipFile(zip_out, "r") as zf:
    bundled_files = zf.namelist()
  print(f" Exported Denigma Task Bundle: {zip_out} ({bundled_files})")

  telemetry_path = work_dir / "rrsi_telemetry.json"
  telemetry_path.write_text(
      json.dumps(
          {
              "champion_version": champion.version,
              "champion_mutation_summary": champion.mutation_summary,
              "execution_mode": args.mode,
              "live_api_used": has_live_key,
              "test_summary": ts,
              "audit_log": [e.__dict__ for e in results["audit_log"]],
              "locus_ucb_counts": optimizer.locus_counts,
              "locus_ucb_gains": optimizer.locus_gains,
              "blind_proposer_history": optimizer.blind_proposer_history,
              "model_tier_usage": results["model_tier_usage"],
              "exported_denigma_zip": str(zip_out),
          },
          indent=2,
      )
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
