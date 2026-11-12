"""Command-Line Interface for Contract-Based RRSI Harness Evolution (`cli.py`).

Supported Modes:
- `--mode inspect` : Inspect harness plugin contract, 5 editable components, standby API keys, and tasks.
- `--mode single`  : Run specific task(s) one by one with any harness & editable state.
- `--mode pilot`   : Run repeated H0 trials on `train` to calibrate RRSI's noise band `delta`.
- `--mode train`   : Evolve editable state on `local_bench_rsi/train` (`--rounds-to-run 1` step-by-step!).
- `--mode test`    : Blind zero-leakage evaluation (`Base H0` vs `Champion`) on `local_bench_rsi/test`.
- `--mode evolve`  : Full multi-round RRSI loop + final held-out test check.
- `--mode demo`    : Quick 2-round RRSI smoke run (`--simulate` for offline test fixture).

Execution Defaults:
- Tasks run **one by one sequentially** (`--parallel-trials 1`).
- API keys use **`SequentialReserveKeyPool`**: `key#1` is the active primary key while
  `key#2 .. key#N` remain in standby reserve, automatically failing over mid-task if
  the active key hits a rate limit (`429`), transient `5xx`/timeout, or auth error (`401`/`403`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from rrsi_exp.contracts import (
    HarnessEditableState,
    LLMConfigurationError,
    load_harness_plugin,
)
from rrsi_exp.llm_client import GeminiModelConfig, GeminiTieredRouter
from rrsi_exp.rrsi_optimizer import (
    RRSIHarnessOptimizer,
    RRSIRegularizationConfig,
    resolve_cost_gain_slope_beta1,
)
from rrsi_exp.sandbox import TrialExecutor
from rrsi_exp.task_loader import TaskSpec, load_tasks_from_dir


def _repo_root() -> Path:
  return Path(__file__).resolve().parents[2]


def _normalize_task_ids(raw_ids: list[str] | None) -> list[str] | None:
  if not raw_ids:
    return None
  out: list[str] = []
  for item in raw_ids:
    for part in str(item).split(","):
      clean = part.strip()
      if clean:
        out.append(clean)
  return out or None


def _resolve_tasks(
    train_dir: Path | None,
    test_dir: Path | None,
    task_ids: list[str] | None,
    use_custom_dockerfile: bool,
) -> tuple[list[TaskSpec], list[TaskSpec], str]:
  """Resolves `train` & `test` tasks from explicit flags, `local_bench_rsi/`, or `tasks/sample_suite/`."""
  root = _repo_root()

  if train_dir is not None or test_dir is not None:
    tr = (
        load_tasks_from_dir(
            train_dir,
            task_ids=task_ids,
            use_custom_dockerfile=use_custom_dockerfile,
        )
        if (train_dir is not None and train_dir.exists())
        else []
    )
    te = (
        load_tasks_from_dir(
            test_dir,
            task_ids=task_ids,
            use_custom_dockerfile=use_custom_dockerfile,
        )
        if (test_dir is not None and test_dir.exists())
        else []
    )
    return tr, te, f"explicit dirs (train={train_dir}, test={test_dir})"

  lb_root = root / "local_bench_rsi"
  lb_train = load_tasks_from_dir(
      lb_root / "train",
      task_ids=task_ids,
      use_custom_dockerfile=use_custom_dockerfile,
  )
  lb_test = load_tasks_from_dir(
      lb_root / "test",
      task_ids=task_ids,
      use_custom_dockerfile=use_custom_dockerfile,
  )
  if lb_train or lb_test:
    return (
        lb_train,
        lb_test,
        f"local_bench_rsi/ (train={len(lb_train)}, test={len(lb_test)})",
    )

  sample_root = root / "tasks" / "sample_suite"
  s_train = load_tasks_from_dir(
      sample_root / "train",
      task_ids=task_ids,
      use_custom_dockerfile=use_custom_dockerfile,
  )
  s_test = load_tasks_from_dir(
      sample_root / "test",
      task_ids=task_ids,
      use_custom_dockerfile=use_custom_dockerfile,
  )
  return (
      s_train,
      s_test,
      f"tasks/sample_suite/ fallback (train={len(s_train)}, test={len(s_test)})",
  )


def _auto_detect_api_keys_file(explicit_file: Path | None) -> Path | None:
  if explicit_file is not None:
    return explicit_file
  default_cfg = _repo_root() / "config" / "api_keys.txt"
  if default_cfg.is_file():
    return default_cfg
  return None


def run_rrsi_workflow(
    mode: str = "demo",
    eval_mode: str = "rrsi",
    iterations: int | None = None,
    rounds_to_run: int | None = None,
    seeds: int | None = None,
    candidates_per_round: int | None = None,
    output_dir: Path | None = None,
    train_dir: Path | None = None,
    test_dir: Path | None = None,
    task_ids: list[str] | None = None,
    harness_dir: Path | None = None,
    editable_state_dir: Path | None = None,
    api_keys_file: Path | None = None,
    rpm_per_key: int = 60,
    rollout_model: str | None = None,
    critic_model: str | None = None,
    proposer_model: str | None = None,
    flash_model: str | None = None,
    pro_model: str | None = None,
    argon_model: str | None = None,
    use_task_dockerfiles: bool = True,
    simulate: bool = False,
    allow_host_fallback: bool = False,
    fresh: bool = False,
    resume_from: Path | None = None,
    parallel_trials: int | None = None,
    max_turns: int = 60,
    max_trial_tokens: int = 2_500_000,
    max_input_tokens: int = 2_000_000,
    max_output_tokens: int = 500_000,
    per_task_retries: int = 1,
    reuse_cached_trials: bool = True,
    skip_final_test: bool = False,
    eval_test_after_train: bool = False,
    noise_band_delta: float | None = None,
    delta_null_quantile: float = 0.90,
    beta0: float = 0.10,
    beta1: float | None = None,
    pilot_calibration_file: Path | None = None,
    enable_simplicity_pruner: bool = False,
    disable_analyst: bool = False,
) -> dict[str, Any]:
  """Executes the requested RRSI mode using the dynamically loaded `AgentHarness` plugin."""
  root = _repo_root()
  pkg_dir = (harness_dir or (root / "harnesses" / "terminus2_base")).resolve()
  harness = load_harness_plugin(pkg_dir)

  active_editable_dir = (
      editable_state_dir.resolve()
      if editable_state_dir is not None
      else harness.default_editable_dir
  )
  ok_state, state_msg = harness.validate_editable_state(active_editable_dir)
  if not ok_state:
    raise ValueError(
        f"Editable state validation failed for {active_editable_dir}: {state_msg}"
    )

  normalized_ids = _normalize_task_ids(task_ids)
  resolved_keys_file = _auto_detect_api_keys_file(api_keys_file)
  model_kwargs: dict[str, Any] = {
      "api_keys_file": resolved_keys_file,
      "rpm_limit": rpm_per_key,
  }
  if rollout_model or flash_model:
    model_kwargs["rollout_model"] = rollout_model or flash_model
  if critic_model or pro_model:
    model_kwargs["critic_model"] = critic_model or pro_model
  if proposer_model or argon_model:
    model_kwargs["proposer_model"] = proposer_model or argon_model
  model_cfg = GeminiModelConfig(**model_kwargs)

  train_tasks, test_tasks, task_source_desc = _resolve_tasks(
      train_dir=train_dir,
      test_dir=test_dir,
      task_ids=normalized_ids,
      use_custom_dockerfile=use_task_dockerfiles,
  )

  num_configured_keys = len(model_cfg.api_keys or [])
  effective_parallel = (
      max(1, int(parallel_trials))
      if parallel_trials is not None
      else (
          1
          if (simulate or num_configured_keys < 2)
          else min(5, max(1, num_configured_keys // 2))
      )
  )

  if mode == "inspect":
    router_preview = GeminiTieredRouter(config=model_cfg)
    if effective_parallel > 1 and router_preview.num_api_keys > 1:
      router_preview.key_pool.configure_worker_shards(effective_parallel)
    report = {
        "mode": "inspect",
        "repo_root": str(root),
        "harness_plugin": {
            "name": harness.name,
            "package_dir": str(harness.package_dir),
            "default_editable_dir": str(harness.default_editable_dir),
            "inspected_editable_dir": str(active_editable_dir),
            "editable_components": [
                asdict(spec) for spec in harness.editable_components()
            ],
        },
        "api_key_pool": {
            "strategy": (
                f"sharded_worker_round_robin_with_backup ({effective_parallel} workers, primary+backup per worker)"
                if effective_parallel > 1
                else "task_sticky_load_balancing_with_mid_task_failover (task 1 -> key#1, task 2 -> key#2, mid-task failover on 429/5xx/401)"
            ),
            "num_keys_discovered": router_preview.num_api_keys,
            "active_primary_slot": router_preview.key_pool.active_slot_id,
            "standby_reserve_keys": router_preview.key_pool.standby_reserve_count(),
            "rpm_per_key": rpm_per_key,
            "keys_file_used": str(resolved_keys_file)
            if resolved_keys_file
            else None,
            "worker_shards": router_preview.key_pool.worker_shards_summary(),
            "slots": router_preview.key_pool.summary(),
        },
        "task_execution_policy": {
            "parallel_trials": effective_parallel,
            "canonical_template": str(root / "local_bench_rsi" / "template_task"),
            "task_source": task_source_desc,
            "train_task_ids": [t.task_id for t in train_tasks],
            "test_task_ids": [t.task_id for t in test_tasks],
        },
    }
    print(json.dumps(report, indent=2))
    return report

  if output_dir is None:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_dir = root / "experiments" / f"{ts}_{mode}"
  output_dir = output_dir.resolve()
  output_dir.mkdir(parents=True, exist_ok=True)

  if not simulate and len(model_cfg.api_keys or []) == 0:
    raise LLMConfigurationError(
        "No Gemini API keys configured! Add keys to `config/api_keys.txt`, "
        "`--api-keys-file`, `GEMINI_API_KEYS`, or `GEMINI_API_KEY` "
        "— or pass `--simulate` explicitly for an offline smoke test."
    )

  responder = None
  if simulate:
    from rrsi_exp.testing.simulator import SimulatedTieredGeminiResponder

    responder = SimulatedTieredGeminiResponder()

  router = GeminiTieredRouter(config=model_cfg, simulated_responder=responder)
  executor = TrialExecutor(
      harness=harness,
      rollout_llm=router.scoped_provider("rollout"),
      use_docker=True,
      allow_host_fallback=allow_host_fallback,
      allowed_runs_root=output_dir / "runs",
  )

  effective_seeds = (
      int(seeds)
      if seeds is not None
      else (1 if mode == "single" else 2)
  )
  m_cands = (
      candidates_per_round
      if candidates_per_round is not None
      else (1 if mode == "demo" and simulate else 2)
  )
  num_iters = iterations if iterations is not None else (2 if mode == "demo" else 20)
  reg_cfg = RRSIRegularizationConfig(
      total_rounds=num_iters,
      trials_per_task_k=effective_seeds,
      candidates_per_round_m=m_cands,
      noise_band_delta=(
          float(noise_band_delta) if noise_band_delta is not None else 0.017
      ),
      delta_null_quantile=float(delta_null_quantile),
      cost_base_allowance_beta0=float(beta0),
      cost_gain_slope_beta1=float(beta1) if beta1 is not None else None,
      max_turns_per_trial=max_turns,
      max_input_tokens=max_input_tokens,
      max_output_tokens=max_output_tokens,
      max_trial_tokens=max_trial_tokens,
      max_parallel_trials=effective_parallel,
      reuse_cached_trials=reuse_cached_trials,
      per_task_infra_retries=per_task_retries,
      verbose_progress=True,
      enable_llm_simplicity_pruner=bool(enable_simplicity_pruner),
      enable_trajectory_analyst=(not disable_analyst),
      evaluation_mode=(
          "hybrid_three_split" if eval_mode == "hybrid_three_split" else "rrsi"
      ),
  )
  optimizer = RRSIHarnessOptimizer(
      harness=harness,
      router=router,
      executor=executor,
      config=reg_cfg,
      work_dir=output_dir,
  )

  runtime_label = (
      f"Docker Sandbox ({executor.docker_image}, no host bind-mounts)"
      if executor.use_docker
      else "Host Subprocess Sandbox (`--allow-host-fallback`)"
  )
  shards_info = router.key_pool.worker_shards_summary()
  shards_desc = ", ".join(
      f"{sh['worker']}:[{','.join(sh['slots'])}]" for sh in shards_info
  )
  api_label = (
      "OFFLINE SCRIPTED TEST FIXTURE (`--simulate`, non-empirical smoke test)"
      if simulate
      else (
          f"SHARDED PARALLEL KEY POOL ({len(shards_info)} workers, total_keys={router.num_api_keys}: {shards_desc})"
          if shards_info
          else (
              f"LIVE GEMINI TASK-STICKY LOAD BALANCING (total_keys={router.num_api_keys}, "
              f"starting={router.key_pool.active_slot_id}, mid-task failover enabled)"
          )
      )
  )
  print("=" * 80)
  print(" RRSI (arXiv:2609.24972) Contract-Based Agent Harness Evolution System")
  print(f" Execution Mode  : {mode.upper()} (parallel_trials={reg_cfg.max_parallel_trials})")
  print(f" Harness Plugin  : {harness.name} ({harness.package_dir})")
  print(f" Editable State  : {active_editable_dir}")
  print(f" Rollout Model   : {model_cfg.rollout_model}")
  print(
      f" RRSI Models     : proposer={model_cfg.proposer_model}, "
      f"critic/analyst={model_cfg.critic_model}"
  )
  print(f" Output Directory: {output_dir}")
  print(f" Task Source     : {task_source_desc}")
  print(f" Sandbox Backend : {runtime_label}")
  print(f" LLM Key Policy  : {api_label}")
  print(
      f" Task Cohort     : |D_train|={len(train_tasks)} (k={effective_seeds} trials/task), "
      f"|D_test|={len(test_tasks)}, max_turns={max_turns}, "
      f"max_in={max_input_tokens:,}, max_out={max_output_tokens:,}"
  )
  print("=" * 80)

  if not simulate:
    required_tiers = (
        ("rollout",)
        if mode in ("single", "pilot", "test", "eval")
        else ("rollout", "critic", "proposer")
    )
    tier_status = router.smoke_test_tiers(tiers=required_tiers)
    print(f" Pre-flight Role Smoke Test: {tier_status}")

  def _persist_router_logs(extra_summary: dict[str, Any] | None = None) -> None:
    calls_path = output_dir / "llm_calls.jsonl"
    open_mode = "w" if fresh else "a"
    with calls_path.open(open_mode, encoding="utf-8") as f_jsonl:
      for item in router.detailed_call_log:
        f_jsonl.write(json.dumps(item) + "\n")
    n_trials_est = max(1, len(train_tasks) * max(1, effective_seeds))
    manifest = {
        "mode": mode,
        "harness_name": harness.name,
        "harness_package_dir": str(harness.package_dir),
        "live_api_used": not simulate,
        "output_dir": str(output_dir),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "noise_band_delta": round(optimizer.config.noise_band_delta, 4),
        "delta_null_quantile": round(optimizer.config.delta_null_quantile, 4),
        "cost_base_allowance_beta0": round(
            optimizer.config.cost_base_allowance_beta0, 4
        ),
        "cost_gain_slope_beta1": resolve_cost_gain_slope_beta1(
            optimizer.config, n_trials_est
        ),
        "pilot_calibration_meta": optimizer.pilot_calibration_meta,
        "model_tier_usage": router.summarize_usage(),
    }
    if extra_summary:
      manifest.update(extra_summary)
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

  # --- MODE: SINGLE TASK RUN ---
  if mode == "single":
    all_single = train_tasks + test_tasks
    if not all_single:
      raise ValueError(
          "No tasks matched! Add tasks to `local_bench_rsi/train/` or check `--task-ids`."
      )
    target_tasks = all_single if normalized_ids else all_single[:1]
    eval_state_dir = output_dir / "evaluated_editable"
    harness.clone_editable_dir(active_editable_dir, eval_state_dir)
    state = HarnessEditableState(
        version="single_eval",
        editable_dir=eval_state_dir,
        mutation_summary=f"Evaluated from {active_editable_dir}",
    )
    records = optimizer.evaluate_cohort(
        state,
        target_tasks,
        split_tag="single_debug",
        seeds=tuple(range(max(1, effective_seeds))),
    )
    for r in records:
      print(
          f"  [Single Task] {r.task_id} (seed={r.seed}, model={model_cfg.flash_model}): "
          f"passed={r.passed}, reward={r.reward:.1f}, turns={r.total_turns}, "
          f"tokens={r.total_tokens}, infra_error={r.infra_error}"
      )
    _persist_router_logs({
        "num_trials": len(records),
        "evaluated_editable_source": str(active_editable_dir),
        "rollout_model": model_cfg.flash_model,
    })
    return {"mode": "single", "records": [r.to_dict() for r in records]}

  # --- MODE: PILOT NOISE-BAND CALIBRATION ---
  if mode == "pilot":
    if not train_tasks:
      raise ValueError("No training tasks found for `--mode pilot`.")
    report = optimizer.run_pilot_calibration(
        train_tasks,
        num_seeds=max(4, effective_seeds * 2),
        eval_seeds_k=max(1, effective_seeds),
        initial_editable_dir=active_editable_dir,
    )
    optimizer.config.noise_band_delta = float(
        report["calibrated_noise_band_delta"]
    )
    print(json.dumps(report, indent=2))
    print(
        f"\n  [Pilot Calibration] H0 Pass Rate={report['overall_mean_score']:.1%} | "
        f"Mixed-Variance Tasks={report['num_mixed_variance_tasks']}/{report['num_tasks']} | "
        f"Calibrated delta={report['calibrated_noise_band_delta']:.4f} "
        f"(q={report['delta_null_quantile']:.2f}, floor={report['delta_floor_2_over_n_trials']:.4f}) | "
        f"Recommended beta_1={report['recommended_beta1']:.2f} | "
        f"Readiness={'OK' if report['policy_model_readiness_ok'] else 'CHECK_COHORT_OR_MODEL (target 20-60% H0 & >=3-4 mixed tasks)'}"
    )
    _persist_router_logs({"pilot_calibration": report})
    return report

  # --- MODE: BLIND HELD-OUT TEST EVALUATION ---
  if mode in ("test", "eval"):
    if not test_tasks:
      raise ValueError(
          "No test tasks found! Place held-out tasks in `local_bench_rsi/test/` "
          "or pass `--test-dir <path>`."
      )
    cand_ckpt = output_dir / "checkpoints" / "latest.json"
    ckpt_champ: HarnessEditableState | None = None
    if cand_ckpt.is_file():
      _, ckpt_champ = optimizer.load_checkpoint(cand_ckpt)

    saved_base_dir = output_dir / "base_editable"
    if optimizer.archive and optimizer.archive[0].editable_dir.is_dir():
      base_state = optimizer.archive[0]
    elif saved_base_dir.is_dir():
      base_state = HarnessEditableState(
          version="H0",
          editable_dir=saved_base_dir.resolve(),
          mutation_summary="Baseline H0 snapshot from training run",
      )
    else:
      base_state = optimizer.create_initial_state(
          harness.default_editable_dir, version="H0"
      )

    champ_dir = editable_state_dir
    champ_version = "Champion"
    champ_summary = "Evaluated champion editable state"
    if champ_dir is None:
      cand_champ_dir = output_dir / "champion_editable"
      if ckpt_champ is not None:
        champ_dir = ckpt_champ.editable_dir
        champ_version = ckpt_champ.version
        champ_summary = ckpt_champ.mutation_summary
      elif cand_champ_dir.is_dir():
        champ_dir = cand_champ_dir
      else:
        raise ValueError(
            "For `--mode test`, pass `--editable-state-dir <path/to/champion_editable>` "
            "or `--output-dir <completed_train_experiment_dir>`."
        )

    champ_state = HarnessEditableState(
        version=champ_version,
        editable_dir=champ_dir.resolve(),
        mutation_summary=champ_summary,
    )
    if seeds is not None:
      seed_list = tuple(range(max(1, int(seeds))))
    elif optimizer.selection_seeds:
      seed_list = tuple(optimizer.selection_seeds)
    else:
      seed_list = tuple(range(max(1, effective_seeds)))
    summary = optimizer.evaluate_blind_test(
        base_state=base_state,
        champion_state=champ_state,
        test_tasks=test_tasks,
        seeds=seed_list,
    )
    print("\n" + "=" * 80)
    print(" Blind Held-Out Test Split Results (`Base H0` vs `Champion`)")
    print(
        f"  Base {summary['base_version']} Pass Rate     : {summary['h0_test_score']:.4f} "
        f"({summary['h0_test_tokens']:.0f} tokens/trial)"
    )
    print(
        f"  Champion {summary['champion_version']} Pass Rate : {summary['champion_test_score']:.4f} "
        f"({summary['champion_test_tokens']:.0f} tokens/trial)"
    )
    print(
        f"  OOD Gain (delta_S)      : {summary['ood_generalization_gain']:+.4f} "
        f"(95% CI={summary['bootstrap_ci_95']}, p_perm={summary['p_value_perm']:.4f})"
    )
    print(f"  Full Markdown Report    : {summary['report_markdown']}")
    _persist_router_logs({"test_summary": summary})
    return summary

  # --- MODES: TRAIN / EVOLVE / DEMO ---
  if not train_tasks:
    raise ValueError(
        "No training tasks found! Add tasks to `local_bench_rsi/train/` or pass `--train-dir`."
    )

  effective_resume = resume_from
  auto_latest_ckpt = output_dir / "checkpoints" / "latest.json"
  if effective_resume is None and not fresh and auto_latest_ckpt.is_file():
    effective_resume = auto_latest_ckpt
    print(f" Auto-resuming from existing checkpoint: {effective_resume}")

  should_run_final_test = (
      eval_test_after_train if mode == "train" else (not skip_final_test)
  )
  seed_list = tuple(range(max(1, effective_seeds)))

  champion, test_summary = optimizer.evolve(
      train_tasks=train_tasks,
      test_tasks=test_tasks,
      num_iterations=num_iters,
      selection_seeds=seed_list,
      fresh=fresh,
      resume_from=effective_resume,
      calibrate_h0_delta=(not simulate and len(seed_list) >= 4),
      initial_editable_dir=active_editable_dir,
      max_rounds_this_call=rounds_to_run,
      run_final_test=should_run_final_test,
      pilot_calibration_path=pilot_calibration_file,
      delta_explicitly_set=(noise_band_delta is not None),
      beta1_explicitly_set=(beta1 is not None),
      require_calibrated_delta=(mode in ("train", "evolve") and not simulate),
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
        f"(Total Tokens: {entry.incumbent_policy_tokens:.0f} -> {entry.mean_policy_tokens:.0f}) "
        f"| Novelty nu_t={entry.structural_novelty_nu}"
    )
    print(f"  Gate Decision      : {entry.rejection_reason}")
    print(f"  Mutation Summary   : {entry.mutation_summary}")

  if test_summary:
    print("\n" + "=" * 80)
    print(" Final Held-Out Test Split (Never Touched During Evolution)")
    print(
        f"  Baseline H0 Test Score      : {test_summary.get('h0_test_score', 0.0):.2f}"
    )
    print(
        f"  Champion {champion.version} Test Score      : "
        f"{test_summary.get('champion_test_score', 0.0):.2f} "
        f"(OOD Gain: {test_summary.get('ood_generalization_gain', 0.0):+.2f})"
    )
    print("=" * 80)

  print(f"\n Champion Editable State : {output_dir / 'champion_editable'}")
  print(f" Per-Round States & Diffs: {output_dir / 'rounds'}")

  n_trials_evolve = max(1, len(train_tasks) * max(1, len(seed_list)))
  telemetry = {
      "harness_name": harness.name,
      "harness_package_dir": str(harness.package_dir),
      "champion_version": champion.version,
      "champion_mutation_summary": champion.mutation_summary,
      "champion_editable_dir": str(output_dir / "champion_editable"),
      "rounds_dir": str(output_dir / "rounds"),
      "execution_mode": mode,
      "evaluation_mode": reg_cfg.evaluation_mode,
      "live_api_used": not simulate,
      "output_dir": str(output_dir),
      "noise_band_delta": round(optimizer.config.noise_band_delta, 4),
      "delta_null_quantile": round(optimizer.config.delta_null_quantile, 4),
      "cost_base_allowance_beta0": round(
          optimizer.config.cost_base_allowance_beta0, 4
      ),
      "cost_gain_slope_beta1": resolve_cost_gain_slope_beta1(
          optimizer.config, n_trials_evolve
      ),
      "test_summary": test_summary,
      "audit_log": [asdict(e) for e in optimizer.audit_log],
      "edit_history": [asdict(r) for r in optimizer.edit_history],
      "accepted_component_counts": optimizer.accepted_component_counts,
      "model_tier_usage": router.summarize_usage(),
  }
  (output_dir / "rrsi_telemetry.json").write_text(
      json.dumps(telemetry, indent=2) + "\n", encoding="utf-8"
  )
  _persist_router_logs({"champion_version": champion.version})
  return telemetry


def main() -> None:
  parser = argparse.ArgumentParser(
      description="RRSI (arXiv:2609.24972) Contract-Based Agent Harness Evolution System"
  )
  parser.add_argument(
      "--mode",
      choices=[
          "inspect",
          "single",
          "pilot",
          "train",
          "test",
          "eval",
          "demo",
          "evolve",
      ],
      default="demo",
      help="Execution mode: inspect, single, pilot, train, test/eval, demo, or evolve",
  )
  parser.add_argument(
      "--eval-mode",
      choices=["rrsi", "hybrid_three_split"],
      default="rrsi",
  )
  parser.add_argument("--iterations", type=int, default=None)
  parser.add_argument(
      "--rounds-to-run",
      type=int,
      default=None,
      help="Step-by-step control: run at most K rounds in this call, then pause cleanly",
  )
  parser.add_argument(
      "--seeds",
      type=int,
      default=None,
      help="Trials per task (default: 1 in `--mode single`, 2 in `pilot`/`train`, or saved `selection_seeds` in `test`)",
  )
  parser.add_argument("--candidates", type=int, default=None)
  parser.add_argument("--output-dir", type=Path, default=None)
  parser.add_argument(
      "--train-dir",
      "--task-dir",
      dest="train_dir",
      type=Path,
      default=None,
      help="Directory of training tasks (or a single custom task directory for `--mode single`)",
  )
  parser.add_argument("--test-dir", type=Path, default=None)
  parser.add_argument("--task-ids", nargs="*", default=None)
  parser.add_argument(
      "--harness-dir",
      type=Path,
      default=None,
      help="Path to a harness plugin directory containing `harness.py` (default: harnesses/terminus2_base)",
  )
  parser.add_argument(
      "--editable-state-dir",
      "--editable-dir",
      dest="editable_state_dir",
      type=Path,
      default=None,
      help=(
          "Editable state folder to run (default: base H0 `harnesses/terminus2_base/editable`; "
          "pass `experiments/<run>/rounds/round_XX/slot_Y_HZ/editable` or `champion_editable` for intermediate/evolved states)"
      ),
  )
  parser.add_argument("--api-keys-file", type=Path, default=None)
  parser.add_argument("--rpm-per-key", type=int, default=60)
  parser.add_argument(
      "--rollout-model",
      "--flash-model",
      "--model",
      dest="rollout_model",
      type=str,
      default=None,
      help="Rollout policy model ID (default: gemini-3.5-flash-lite)",
  )
  parser.add_argument(
      "--critic-model",
      "--pro-model",
      dest="critic_model",
      type=str,
      default=None,
      help="Analyst / Leakage Critic / Pruner model ID (default: gemini-3.8-flash)",
  )
  parser.add_argument(
      "--proposer-model",
      "--argon-model",
      dest="proposer_model",
      type=str,
      default=None,
      help="Proposer model ID (default: gemini-3.1-pro-preview)",
  )
  parser.add_argument(
      "--no-task-dockerfiles",
      action="store_true",
      help="Always use the shared default sandbox image instead of per-task Dockerfiles",
  )
  parser.add_argument("--simulate", action="store_true")
  parser.add_argument("--allow-host-fallback", action="store_true")
  parser.add_argument("--fresh", action="store_true")
  parser.add_argument("--resume", type=Path, default=None)
  parser.add_argument(
      "--parallel-trials",
      type=int,
      default=None,
      help="Number of concurrent task sandboxes (default: auto 5 workers x 2 keys when 10 API keys are configured, else 1)",
  )
  parser.add_argument(
      "--max-turns",
      type=int,
      default=60,
      help="Maximum agent turns per trial (default: 60)",
  )
  parser.add_argument(
      "--max-input-tokens",
      type=int,
      default=2_000_000,
      help="Cumulative input/prompt token cap across all turns & compaction calls of a trial (default: 2,000,000)",
  )
  parser.add_argument(
      "--max-output-tokens",
      type=int,
      default=500_000,
      help="Cumulative output (completion + thoughts) token cap across a trial (default: 500,000)",
  )
  parser.add_argument(
      "--max-trial-tokens",
      type=int,
      default=2_500_000,
      help="Cumulative total token safety cap across all turns of a single trial (default: 2,500,000)",
  )
  parser.add_argument("--per-task-retries", type=int, default=1)
  parser.add_argument("--no-trial-cache", action="store_true")
  parser.add_argument("--skip-final-test", action="store_true")
  parser.add_argument("--eval-test-after-train", action="store_true")
  parser.add_argument(
      "--noise-band-delta",
      type=float,
      default=None,
      help="Explicit RRSI noise band `delta` (overrides `pilot_calibration.json`)",
  )
  parser.add_argument(
      "--delta-null-quantile",
      type=float,
      default=0.90,
      help="Empirical null quantile for `--mode pilot` calibration (default: 0.90)",
  )
  parser.add_argument(
      "--beta0",
      type=float,
      default=0.10,
      help="Base relative cost allowance `beta_0` in RRSI Eq. 7 (default: 0.10)",
  )
  parser.add_argument(
      "--beta1",
      type=float,
      default=None,
      help="Score-gain cost slope `beta_1` in RRSI Eq. 7 (default: auto-scales to `0.25 * N_trials`)",
  )
  parser.add_argument(
      "--pilot-calibration-file",
      type=Path,
      default=None,
      help="Path to `pilot_calibration.json` produced by `--mode pilot` (auto-detected inside `--output-dir`)",
  )
  parser.add_argument(
      "--enable-simplicity-pruner",
      action="store_true",
      help="Enable optional `pro`-tier Simplicity Pruner before integrity & Leakage Critic checks (off by default)",
  )
  parser.add_argument(
      "--disable-analyst",
      action="store_true",
      help="Disable the cached batched `pro`-tier Trajectory Analyst (`F_t`) step",
  )

  args = parser.parse_args()
  run_rrsi_workflow(
      mode=args.mode,
      eval_mode=args.eval_mode,
      iterations=args.iterations,
      rounds_to_run=args.rounds_to_run,
      seeds=args.seeds,
      candidates_per_round=args.candidates,
      output_dir=args.output_dir,
      train_dir=args.train_dir,
      test_dir=args.test_dir,
      task_ids=args.task_ids,
      harness_dir=args.harness_dir,
      editable_state_dir=args.editable_state_dir,
      api_keys_file=args.api_keys_file,
      rpm_per_key=args.rpm_per_key,
      rollout_model=args.rollout_model,
      critic_model=args.critic_model,
      proposer_model=args.proposer_model,
      use_task_dockerfiles=(not args.no_task_dockerfiles),
      simulate=args.simulate,
      allow_host_fallback=args.allow_host_fallback,
      fresh=args.fresh,
      resume_from=args.resume,
      parallel_trials=args.parallel_trials,
      max_turns=args.max_turns,
      max_trial_tokens=args.max_trial_tokens,
      max_input_tokens=args.max_input_tokens,
      max_output_tokens=args.max_output_tokens,
      per_task_retries=args.per_task_retries,
      reuse_cached_trials=(not args.no_trial_cache),
      skip_final_test=args.skip_final_test,
      eval_test_after_train=args.eval_test_after_train,
      noise_band_delta=args.noise_band_delta,
      delta_null_quantile=args.delta_null_quantile,
      beta0=args.beta0,
      beta1=args.beta1,
      pilot_calibration_file=args.pilot_calibration_file,
      enable_simplicity_pruner=args.enable_simplicity_pruner,
      disable_analyst=args.disable_analyst,
  )
