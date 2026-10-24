"""Command-Line Interface for RRSI (arXiv:2609.24972) + AIDE^2 (arXiv:2609.26457).

Supported Modes:
- `--mode single` : Run 1-3 Terminal-Bench 2 / Harbor tasks with H0 to verify containers & verifiers.
- `--mode pilot`  : Run repeated H0 trials to calibrate RRSI's empirical noise band delta.
- `--mode demo`   : Run a 2-round RRSI workflow (use `--simulate` for offline scripted test fixture).
- `--mode evolve` : Run the full multi-round RRSI evolutionary loop (Table 5 defaults).

Key Safeguards (v0.4.0):
- Never silently falls back to the simulator: requires either `GEMINI_API_KEY`
  or an explicit `--simulate` flag.
- Writes all run outputs under `experiments/<timestamp>_<mode>/` (or `--output-dir`),
  keeping the repository root clean for code and docs.
- `--fresh` defaults to `False`, and `--resume <checkpoint.json>` restores full state.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from rrsi_exp.benchmark_tasks import build_benchmark_splits
from rrsi_exp.denigma_zip_exporter import (
    export_denigma_task_zip,
    validate_denigma_zip,
)
from rrsi_exp.gemini_tiered_client import (
    GeminiModelConfig,
    GeminiTieredRouter,
    LLMConfigurationError,
)
from rrsi_exp.rrsi_optimizer import (
    RRSIHarnessOptimizer,
    RRSIRegularizationConfig,
)
from rrsi_exp.tasks.tb2_loader import load_tb2_tasks_from_dir
from rrsi_exp.terminus2_local_harness import (
    TerminalBenchTask,
    Terminus2HarnessConfig,
    Terminus2LocalRunner,
)


def _resolve_tasks(
    tb2_dir: Path | None,
    task_ids: list[str] | None,
    build_task_images: bool,
) -> tuple[list[TerminalBenchTask], list[TerminalBenchTask], list[TerminalBenchTask]]:
  """Loads tasks from `--tb2-dir` (or built-in `tasks/tb2` / cohort)."""
  if tb2_dir is not None:
    loaded = load_tb2_tasks_from_dir(
        tb2_dir, task_ids=task_ids, use_custom_dockerfile=build_task_images
    )
    train = [t for t in loaded if t.split in ("evolve", "train")]
    sel = [t for t in loaded if t.split == "selection"]
    test = [t for t in loaded if t.split == "test"]
    if not train and loaded:
      train = loaded
    return train, sel, test

  default_tb2 = Path(__file__).resolve().parents[2] / "tasks" / "tb2"
  if default_tb2.exists():
    loaded = load_tb2_tasks_from_dir(
        default_tb2, task_ids=task_ids, use_custom_dockerfile=build_task_images
    )
    if loaded:
      train = [t for t in loaded if t.split in ("evolve", "train")]
      sel = [t for t in loaded if t.split == "selection"]
      test = [t for t in loaded if t.split == "test"]
      return train, sel, test

  return build_benchmark_splits()


def run_rrsi_workflow(
    mode: str = "demo",
    eval_mode: str = "rrsi",
    iterations: int | None = None,
    seeds: int = 2,
    candidates_per_round: int | None = None,
    output_dir: Path | None = None,
    tb2_dir: Path | None = None,
    task_ids: list[str] | None = None,
    build_task_images: bool = False,
    simulate: bool = False,
    allow_host_fallback: bool = False,
    fresh: bool = False,
    resume_from: Path | None = None,
    parallel_trials: int = 4,
    max_turns: int = 30,
) -> dict[str, Any]:
  """Runs the requested RRSI workflow mode and writes outputs to `output_dir`."""
  if output_dir is None:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_dir = Path.cwd() / "experiments" / f"{ts}_{mode}"
  output_dir = output_dir.resolve()
  output_dir.mkdir(parents=True, exist_ok=True)

  has_live_key = bool(os.environ.get("GEMINI_API_KEY"))
  if not simulate and not has_live_key:
    raise LLMConfigurationError(
        "GEMINI_API_KEY is not set in the environment. "
        "Set GEMINI_API_KEY for a live Gemini API run, or pass `--simulate` "
        "explicitly to run with the offline scripted test fixture."
    )

  responder = None
  if simulate:
    from rrsi_exp.testing.simulator import SimulatedTieredGeminiResponder

    responder = SimulatedTieredGeminiResponder()

  model_cfg = GeminiModelConfig()
  router = GeminiTieredRouter(config=model_cfg, simulated_responder=responder)
  runner = Terminus2LocalRunner(
      router=router,
      rollout_tier="flash",
      use_docker=True,
      allow_host_fallback=allow_host_fallback,
      allowed_runs_root=output_dir / "runs",
  )

  train_tasks, selection_tasks, test_tasks = _resolve_tasks(
      tb2_dir=tb2_dir,
      task_ids=task_ids,
      build_task_images=build_task_images,
  )
  evolve_cohort = train_tasks + selection_tasks

  m_cands = (
      candidates_per_round
      if candidates_per_round is not None
      else (1 if mode == "demo" and simulate else 2)
  )
  num_iters = iterations if iterations is not None else (2 if mode == "demo" else 20)
  reg_cfg = RRSIRegularizationConfig(
      total_rounds=num_iters,
      trials_per_task_k=seeds,
      candidates_per_round_m=m_cands,
      max_parallel_trials=parallel_trials,
      evaluation_mode="hybrid_three_split"
      if eval_mode == "hybrid_three_split"
      else "rrsi",
  )
  optimizer = RRSIHarnessOptimizer(
      router=router,
      runner=runner,
      config=reg_cfg,
      work_dir=output_dir,
  )

  runtime_label = (
      f"Docker Container ({runner.docker_image}, root inside container, no host bind-mount)"
      if runner.use_docker
      else "Host Fallback /usr/bin/tmux (unit-test mode)"
  )
  api_label = (
      "OFFLINE SCRIPTED TEST FIXTURE (`--simulate`, non-empirical smoke test)"
      if simulate
      else "LIVE GEMINI REST API (`x-goog-api-key` header)"
  )
  print("=" * 78)
  print(" RRSI (arXiv:2609.24972) + AIDE^2 (arXiv:2609.26457) Terminus-2 Optimizer")
  print(f" Execution Mode  : {mode.upper()} (eval_mode={reg_cfg.evaluation_mode})")
  print(f" Output Directory: {output_dir}")
  print(f" Runtime Backend : {runtime_label}")
  print(f" LLM API Mode    : {api_label}")
  print(
      f" Task Cohort     : |D_evolve|={len(evolve_cohort)} (k={seeds} trials/task), "
      f"|D_test|={len(test_tasks)}, max_turns={max_turns}"
  )
  print("=" * 78)

  if not simulate:
    tier_status = router.smoke_test_tiers()
    print(f" Pre-flight Tier Smoke Test: {tier_status}")

  if mode == "single":
    all_single = evolve_cohort + test_tasks
    target_tasks = all_single if task_ids else all_single[: max(1, min(3, len(all_single)))]
    h0 = Terminus2HarnessConfig(version="H0", max_turns=max_turns)
    records = optimizer.evaluate_cohort(
        h0, target_tasks, split_tag="single_debug", seeds=(0,)
    )
    for r in records:
      print(
          f"  [Single Task] {r.task_id}: passed={r.passed}, reward={r.reward:.1f}, "
          f"turns={r.total_turns}, tokens={r.policy_tokens}, msg={r.verification_message}"
      )
    return {"mode": "single", "records": [asdict(r) for r in records]}

  if mode == "pilot":
    report = optimizer.run_pilot_calibration(
        evolve_cohort, num_seeds=max(4, seeds * 2)
    )
    print(json.dumps(report, indent=2))
    return report

  seed_list = tuple(range(max(1, seeds)))

  champion, test_summary = optimizer.evolve(
      train_tasks=train_tasks,
      selection_tasks=selection_tasks,
      test_tasks=test_tasks,
      num_iterations=num_iters,
      selection_seeds=seed_list,
      fresh=fresh,
      resume_from=resume_from,
      calibrate_h0_delta=(not simulate and len(seed_list) >= 2),
  )

  for entry in optimizer.audit_log:
    status = (
        "PROMOTED TO CHAMPION"
        if entry.promoted_to_incumbent
        else (
            "ADMISSIBLE"
            if entry.accepted
            else f"REJECTED [{entry.outcome_category}]"
        )
    )
    overfit_tag = (
        " [OVERFITTING CAUGHT PRE-ROLLOUT!]"
        if entry.overfitting_caught_in_act
        else ""
    )
    print(
        f"\n[Round {entry.iteration} | Slot {entry.candidate_slot}] "
        f"{entry.parent_version} -> {entry.candidate_version}: {status}{overfit_tag}"
    )
    print(
        f"  Cosine Budget b_t={entry.edit_budget_b_t} | Stalled sigma_t={entry.stalled_sigma_t} "
        f"| B_t={entry.unproductive_components_b_t} | Components={entry.actually_changed_components} "
        f"| Diff={entry.diff_file}"
    )
    print(
        f"  Evolve Score S_hat : {entry.incumbent_evolve_reward:.3f} -> {entry.evolve_mean_reward:.3f} "
        f"(delta_S={entry.delta_s:+.3f}, delta={entry.noise_band_delta:.3f}, S*={entry.s_star:.3f})"
    )
    print(
        f"  Token Cost delta_C : {entry.delta_c:+.3f} "
        f"(Policy Tokens: {entry.incumbent_policy_tokens:.0f} -> {entry.mean_policy_tokens:.0f}) "
        f"| Novelty nu_t={entry.structural_novelty_nu}"
    )
    print(
        f"  Diagnostics        : 95% Bootstrap CI={entry.bootstrap_ci_95}, "
        f"p_perm={entry.p_value_perm:.4f}, valid_pairs={entry.num_valid_pairs}, "
        f"excluded_infra={entry.num_excluded_infra_pairs}"
    )
    print(f"  Gate Decision      : {entry.rejection_reason}")
    print(f"  Mutation Summary   : {entry.mutation_summary}")

  print("\n" + "=" * 78)
  print(" Final Held-Out Test Split (Out-of-Distribution Check - Never Touched During Evolution)")
  print(f"  Baseline H0 Test Score      : {test_summary.get('h0_test_score', 0.0):.2f}")
  print(
      f"  Champion {champion.version} Test Score      : "
      f"{test_summary.get('champion_test_score', 0.0):.2f} "
      f"(OOD Gain: {test_summary.get('ood_generalization_gain', 0.0):+.2f})"
  )
  print("=" * 78)

  exports_dir = output_dir / "exports"
  exports_dir.mkdir(parents=True, exist_ok=True)
  export_task = test_tasks[0] if test_tasks else evolve_cohort[0]
  zip_out = exports_dir / f"denigma_{export_task.task_id}_{champion.version}.zip"
  export_denigma_task_zip(
      harness=champion,
      task=export_task,
      output_zip_path=zip_out,
  )
  valid_zip, zip_files = validate_denigma_zip(zip_out)
  if not valid_zip:
    raise RuntimeError(f"Denigma zip validation failed for {zip_out}")
  print(f" Exported Denigma Task Bundle: {zip_out} ({zip_files})")

  telemetry = {
      "champion_version": champion.version,
      "champion_mutation_summary": champion.mutation_summary,
      "execution_mode": mode,
      "evaluation_mode": reg_cfg.evaluation_mode,
      "live_api_used": not simulate,
      "simulated_fixture_note": (
          "Scripted offline test fixture (--simulate); non-empirical smoke test."
          if simulate
          else "Live Gemini API evaluation."
      ),
      "output_dir": str(output_dir),
      "test_summary": test_summary,
      "audit_log": [asdict(e) for e in optimizer.audit_log],
      "edit_history": [asdict(r) for r in optimizer.edit_history],
      "accepted_component_counts": optimizer.accepted_component_counts,
      "model_tier_usage": router.summarize_usage(),
      "exported_denigma_zip": str(zip_out),
  }
  (output_dir / "rrsi_telemetry.json").write_text(
      json.dumps(telemetry, indent=2)
  )
  return telemetry


def main() -> None:
  parser = argparse.ArgumentParser(
      description="RRSI (arXiv:2609.24972) + AIDE^2 (arXiv:2609.26457) Terminus-2 Optimizer"
  )
  parser.add_argument(
      "--mode",
      choices=["single", "pilot", "demo", "evolve"],
      default="demo",
      help="Execution mode: single (debug TB2/Harbor tasks), pilot (calibrate H0 delta), demo, or evolve",
  )
  parser.add_argument(
      "--eval-mode",
      choices=["rrsi", "hybrid_three_split"],
      default="rrsi",
      help="Evaluation architecture: 'rrsi' (one evolve set + held-out test, full history) or 'hybrid_three_split'",
  )
  parser.add_argument(
      "--iterations",
      type=int,
      default=None,
      help="Number of evolutionary rounds T (defaults to 2 for demo, 20 for evolve)",
  )
  parser.add_argument(
      "--seeds",
      type=int,
      default=2,
      help="Number of trials per task k (RRSI Table 5 default: k=2)",
  )
  parser.add_argument(
      "--candidates",
      type=int,
      default=None,
      help="Number of candidate proposals per round m (RRSI Table 5 default: m=2)",
  )
  parser.add_argument(
      "--output-dir",
      type=Path,
      default=None,
      help="Output directory for this run (defaults to experiments/<timestamp>_<mode>)",
  )
  parser.add_argument(
      "--tb2-dir",
      type=Path,
      default=None,
      help="Path to a Terminal-Bench 2 / Harbor tasks directory",
  )
  parser.add_argument(
      "--task-ids",
      nargs="*",
      default=None,
      help="Optional subset of task IDs to load from --tb2-dir",
  )
  parser.add_argument(
      "--build-task-images",
      action="store_true",
      help="Build per-task Dockerfiles instead of using the shared sandbox image",
  )
  parser.add_argument(
      "--simulate",
      action="store_true",
      help="Explicitly use the offline scripted simulator fixture instead of live Gemini API",
  )
  parser.add_argument(
      "--allow-host-fallback",
      action="store_true",
      help="Allow falling back to host /usr/bin/tmux if Docker daemon is unavailable (for unit tests)",
  )
  parser.add_argument(
      "--fresh",
      action="store_true",
      help="Remove existing audit_log.jsonl in --output-dir before starting (default: False)",
  )
  parser.add_argument(
      "--resume",
      type=Path,
      default=None,
      help="Path to a saved checkpoint JSON file (`checkpoints/latest.json`) to resume from",
  )
  parser.add_argument(
      "--parallel-trials",
      type=int,
      default=4,
      help="Maximum parallel Docker trial evaluations (default: 4)",
  )
  parser.add_argument(
      "--max-turns",
      type=int,
      default=30,
      help="Maximum turns per trial rollout (default: 30)",
  )
  args = parser.parse_args()
  run_rrsi_workflow(
      mode=args.mode,
      eval_mode=args.eval_mode,
      iterations=args.iterations,
      seeds=args.seeds,
      candidates_per_round=args.candidates,
      output_dir=args.output_dir,
      tb2_dir=args.tb2_dir,
      task_ids=args.task_ids,
      build_task_images=args.build_task_images,
      simulate=args.simulate,
      allow_host_fallback=args.allow_host_fallback,
      fresh=args.fresh,
      resume_from=args.resume,
      parallel_trials=args.parallel_trials,
      max_turns=args.max_turns,
  )


if __name__ == "__main__":
  main()
