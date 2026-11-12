"""Unit & End-to-End tests for RRSI Gate, Zero-Coupling Boundary, Step-by-Step Rounds, and Blind Test (`rrsi_optimizer.py`)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
import unittest

from rrsi_exp.contracts import (
    LLMContextOverflowError,
    LLMInfrastructureError,
    RolloutStep,
    TrajectoryRecord,
    load_harness_plugin,
)
from rrsi_exp.llm_client import GeminiModelConfig, GeminiTieredRouter
from rrsi_exp.rrsi_optimizer import (
    EditHistoryRecord,
    RRSIHarnessOptimizer,
    RRSIRegularizationConfig,
    calibrate_noise_band_delta,
    compute_cosine_edit_budget,
    compute_rrsi_acceptance_gate,
    deterministic_leakage_scan,
    resolve_cost_gain_slope_beta1,
)
from rrsi_exp.sandbox import TrialExecutor
from rrsi_exp.task_loader import TaskSpec, load_tasks_from_dir
from rrsi_exp.testing.simulator import SimulatedTieredGeminiResponder


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_RRSI_DIR = REPO_ROOT / "src" / "rrsi_exp"
TERMINUS2_DIR = REPO_ROOT / "harnesses" / "terminus2_base"


def _traj(
    task_id: str,
    version: str,
    seed: int,
    reward: float,
    tokens: int = 1000,
    infra_error: bool = False,
) -> TrajectoryRecord:
  return TrajectoryRecord(
      task_id=task_id,
      harness_version=version,
      seed=seed,
      passed=reward >= 0.999,
      reward=reward,
      verification_message="PASS" if reward >= 0.999 else "FAIL",
      total_turns=2,
      policy_tokens=tokens,
      subagent_tokens=0,
      total_tokens=tokens,
      steps=[],
      infra_error=infra_error,
  )


class TestRRSIGateAndEndToEndWorkflow(unittest.TestCase):

  def test_zero_terminus2_imports_inside_rrsi_exp(self) -> None:
    """Guarantees `src/rrsi_exp/` has ZERO Python import dependencies on `terminus2_base`."""
    for py_file in sorted(SRC_RRSI_DIR.rglob("*.py")):
      tree = ast.parse(py_file.read_text(encoding="utf-8"))
      for node in ast.walk(tree):
        if isinstance(node, ast.Import):
          for alias in node.names:
            self.assertNotIn(
                "terminus2",
                alias.name,
                f"Forbidden harness import in {py_file}: {alias.name}",
            )
        elif isinstance(node, ast.ImportFrom):
          mod = node.module or ""
          self.assertNotIn(
              "terminus2",
              mod,
              f"Forbidden harness from-import in {py_file}: {mod}",
          )

  def test_cosine_edit_budget_and_rrsi_algorithm2_gate(self) -> None:
    self.assertEqual(compute_cosine_edit_budget(1, total_rounds=20, b_min=1, b_max=4), 4)
    self.assertEqual(compute_cosine_edit_budget(20, total_rounds=20, b_min=1, b_max=4), 1)

    cfg = RRSIRegularizationConfig(noise_band_delta=0.05)
    inc = [_traj("t1", "H0", 0, 0.0, 1000), _traj("t2", "H0", 0, 1.0, 1000)]

    # 1. Above noise band (+0.50 > 0.05) with reasonable token cost -> ACCEPTED
    cand_good = [_traj("t1", "H1", 0, 1.0, 1200), _traj("t2", "H1", 0, 1.0, 1200)]
    g1 = compute_rrsi_acceptance_gate(
        inc, cand_good, s_star=0.5, candidate_components=["control_flow"],
        accepted_component_counts={}, config=cfg,
    )
    self.assertTrue(g1.passed)
    self.assertEqual(g1.admissibility_branch, "above_noise_band")

    # 2. Within noise band (delta_S = 0.0) + novel structural `skill` (`nu_t = 1`) -> ACCEPTED
    cand_novel = [_traj("t1", "H2", 0, 0.0, 1000), _traj("t2", "H2", 0, 1.0, 1000)]
    g2 = compute_rrsi_acceptance_gate(
        inc, cand_novel, s_star=0.5, candidate_components=["skill"],
        accepted_component_counts={"skill": 0}, config=cfg,
    )
    self.assertTrue(g2.passed)
    self.assertEqual(g2.admissibility_branch, "within_noise_band")
    self.assertEqual(g2.structural_novelty_nu, 1)

    # 3. Stability floor violation (cand_score=0.0 < s_star - delta = 0.45) -> REJECTED
    cand_bad = [_traj("t1", "H3", 0, 0.0, 1000), _traj("t2", "H3", 0, 0.0, 1000)]
    g3 = compute_rrsi_acceptance_gate(
        inc, cand_bad, s_star=0.5, candidate_components=["prompt"],
        accepted_component_counts={}, config=cfg,
    )
    self.assertFalse(g3.passed)
    self.assertEqual(g3.admissibility_branch, "rejected_stability_floor")

    # 4. Paired `(task_id, seed)` infra_error exclusion when <= max_infra_error_rate
    cfg_infra = RRSIRegularizationConfig(noise_band_delta=0.05, max_infra_error_rate=0.30)
    inc_5 = [_traj(f"t{i}", "H0", 0, 0.0, 1000) for i in range(5)]
    cand_5 = [
        _traj("t0", "H4", 0, 0.0, 0, infra_error=True),
        _traj("t1", "H4", 0, 1.0, 1000),
        _traj("t2", "H4", 0, 1.0, 1000),
        _traj("t3", "H4", 0, 1.0, 1000),
        _traj("t4", "H4", 0, 1.0, 1000),
    ]
    g4 = compute_rrsi_acceptance_gate(
        inc_5, cand_5, s_star=0.0, candidate_components=["control_flow"],
        accepted_component_counts={}, config=cfg_infra,
    )
    self.assertTrue(g4.passed)
    self.assertEqual(g4.num_excluded_infra_pairs, 1)
    self.assertEqual(g4.num_valid_pairs, 4)

  def test_end_to_end_sequential_rounds_state_snapshots_cache_and_blind_test(
      self,
  ) -> None:
    harness = load_harness_plugin(TERMINUS2_DIR)
    train_tasks = load_tasks_from_dir(REPO_ROOT / "tasks" / "sample_suite" / "train")
    test_tasks = load_tasks_from_dir(REPO_ROOT / "tasks" / "sample_suite" / "test")

    with tempfile.TemporaryDirectory() as tmp:
      work_dir = Path(tmp) / "exp_rrsi"
      responder = SimulatedTieredGeminiResponder()
      router = GeminiTieredRouter(
          config=GeminiModelConfig(api_key=None),
          simulated_responder=responder,
      )
      executor = TrialExecutor(
          harness=harness,
          rollout_llm=router.scoped_provider("flash"),
          use_docker=False,
          allow_host_fallback=True,
          allowed_runs_root=work_dir / "runs",
      )
      # On this 3-task x 1-seed (`N_trials = 3`) unit fixture, H1 adds a 3rd verification
      # turn (`delta_C = +1.54`); pass explicit `cost_gain_slope_beta1=2.0` here while
      # `resolve_cost_gain_slope_beta1` (`0.25 * N_trials`) is tested separately below.
      cfg = RRSIRegularizationConfig(
          total_rounds=3,
          trials_per_task_k=1,
          candidates_per_round_m=2,
          cost_gain_slope_beta1=2.0,
          max_parallel_trials=1,
          reuse_cached_trials=True,
      )
      optimizer = RRSIHarnessOptimizer(
          harness=harness,
          router=router,
          executor=executor,
          config=cfg,
          work_dir=work_dir,
      )

      # Step 1: Run ONLY Round 1 (`max_rounds_this_call=1`, `run_final_test=False`)
      champ_r1, test_r1 = optimizer.evolve(
          train_tasks=train_tasks,
          test_tasks=test_tasks,
          num_iterations=3,
          selection_seeds=(0,),
          max_rounds_this_call=1,
          run_final_test=False,
      )
      self.assertEqual(test_r1, {})
      self.assertEqual(champ_r1.version, "H1")
      self.assertEqual(len(optimizer.audit_log), 2)
      self.assertEqual(responder.analyze_count, 1)

      # Slot 1 (`H1`) accepted (`0.0 -> 1.0`), Slot 2 (`H2`) caught pre-rollout by Leakage Critic (`0` valid pairs)!
      self.assertTrue(optimizer.audit_log[0].promoted_to_incumbent)
      self.assertEqual(optimizer.audit_log[0].evolve_mean_reward, 1.0)
      self.assertTrue(optimizer.audit_log[1].overfitting_caught_in_act)
      self.assertEqual(optimizer.audit_log[1].num_valid_pairs, 0)
      # Pre-rollout rejections must NOT pollute measured `L_t` (`edit_history`)!
      self.assertEqual(len(optimizer.edit_history), 1)
      self.assertEqual(optimizer.edit_history[0].candidate_version, "H1")

      # Verify separate editable state snapshots exist on disk for H0, Round 1 Slot 1/2, and Champion
      self.assertTrue((work_dir / "base_editable" / "2_control_flow" / "completion_gate.txt").is_file())
      self.assertTrue((work_dir / "champion_editable" / "2_control_flow" / "completion_gate.txt").is_file())
      self.assertTrue((work_dir / "rounds" / "round_01" / "slot_1_H1" / "editable").is_dir())
      self.assertTrue((work_dir / "rounds" / "round_01" / "slot_1_H1" / "diff_vs_parent.patch").is_file())
      self.assertTrue((work_dir / "rounds" / "round_01" / "analyst_diagnosis.json").is_file())
      self.assertIn(
          "MANDATORY RRSI PRE-COMPLETION VERIFICATION GATE",
          (work_dir / "champion_editable" / "2_control_flow" / "completion_gate.txt").read_text(
              encoding="utf-8"
          ),
      )

      # Verify disk trajectory cache reuses completed trials with 0 new rollout LLM calls
      calls_before_cache = len(router.call_history)
      cached_records = optimizer.evaluate_cohort(
          champ_r1, train_tasks, split_tag="train", seeds=(0,)
      )
      self.assertEqual(len(cached_records), 3)
      self.assertEqual(len(router.call_history), calls_before_cache)

      # Step 2: Resume Round 2 from `checkpoints/latest.json` (`H1` is new incumbent -> Analyst runs once for `H1`)
      optimizer_r2 = RRSIHarnessOptimizer(
          harness=harness,
          router=router,
          executor=executor,
          config=cfg,
          work_dir=work_dir,
      )
      champ_r2, _ = optimizer_r2.evolve(
          train_tasks=train_tasks,
          test_tasks=test_tasks,
          num_iterations=3,
          selection_seeds=(0,),
          resume_from=work_dir / "checkpoints" / "latest.json",
          max_rounds_this_call=1,
          run_final_test=False,
      )
      self.assertEqual(champ_r2.version, "H1")
      self.assertEqual(len(optimizer_r2.audit_log), 4)
      self.assertEqual(responder.analyze_count, 2)

      # Step 2b: Resume Round 3 from `checkpoints/latest.json` (`H1` unchanged -> Analyst diagnosis reused from cache!)
      optimizer_r3 = RRSIHarnessOptimizer(
          harness=harness,
          router=router,
          executor=executor,
          config=cfg,
          work_dir=work_dir,
      )
      champ_r3, _ = optimizer_r3.evolve(
          train_tasks=train_tasks,
          test_tasks=test_tasks,
          num_iterations=3,
          selection_seeds=(0,),
          resume_from=work_dir / "checkpoints" / "latest.json",
          max_rounds_this_call=1,
          run_final_test=False,
      )
      self.assertEqual(champ_r3.version, "H1")
      self.assertEqual(responder.analyze_count, 2)
      r3_diag_meta = json.loads(
          (work_dir / "rounds" / "round_03" / "analyst_diagnosis.json").read_text(
              encoding="utf-8"
          )
      )
      self.assertTrue(r3_diag_meta["reused_from_cache"])

      # Step 3: Blind Held-Out Test Evaluation (`Base H0` vs `Champion H1` on unseen `D_test`)
      h0_state = optimizer_r3.create_initial_state(
          harness.default_editable_dir, version="H0"
      )
      blind_summary = optimizer_r3.evaluate_blind_test(
          base_state=h0_state,
          champion_state=champ_r3,
          test_tasks=test_tasks,
          seeds=(0,),
      )
      self.assertEqual(blind_summary["h0_test_score"], 0.0)
      self.assertEqual(blind_summary["champion_test_score"], 1.0)
      self.assertEqual(blind_summary["ood_generalization_gain"], 1.0)
      self.assertTrue(Path(blind_summary["report_markdown"]).is_file())
      self.assertTrue(
          (work_dir / "blind_test_eval" / "champion_vs_base.patch").is_file()
      )

  def test_within_band_non_degradation_total_tokens_and_beta1_scaling(self) -> None:
    cfg_auto = RRSIRegularizationConfig(noise_band_delta=0.10)
    self.assertEqual(resolve_cost_gain_slope_beta1(cfg_auto, 20), 5.0)
    self.assertEqual(resolve_cost_gain_slope_beta1(cfg_auto, 178), 44.5)

    # 10 tasks x 2 seeds = 20 trials; incumbent passes 10/20 (`0.50`) at 1000 tokens
    inc_20 = [
        _traj(f"t{i}", "H0", s, 1.0 if i < 5 else 0.0, tokens=1000)
        for i in range(10)
        for s in (0, 1)
    ]

    # 1. Within-band candidate (`delta_S = -0.05`, within `delta = 0.10`) that is 50% cheaper
    # AND introduces novel `skill` (`nu_t = 1`) MUST BE REJECTED because `Delta S < 0`!
    cand_worse = []
    for i in range(10):
      for s in (0, 1):
        # Drop 1 pass on (t4, seed 1) -> 9/20 = 0.45 (`delta_S = -0.05`)
        rew = 0.0 if (i == 4 and s == 1) else (1.0 if i < 5 else 0.0)
        cand_worse.append(_traj(f"t{i}", "H1", s, rew, tokens=500))

    g_worse = compute_rrsi_acceptance_gate(
        inc_20,
        cand_worse,
        s_star=0.50,
        candidate_components=["skill"],
        accepted_component_counts={"skill": 0},
        config=cfg_auto,
    )
    self.assertFalse(g_worse.passed)
    self.assertEqual(g_worse.admissibility_branch, "rejected_within_noise_band")
    self.assertIn("delta_S >= 0", g_worse.gate_reason)

    # 2. Within-band candidate with `delta_S = 0.0` (`>= 0`) and lower `total_tokens` -> ACCEPTED
    cand_cheaper = [
        _traj(f"t{i}", "H2", s, 1.0 if i < 5 else 0.0, tokens=800)
        for i in range(10)
        for s in (0, 1)
    ]
    g_cheaper = compute_rrsi_acceptance_gate(
        inc_20,
        cand_cheaper,
        s_star=0.50,
        candidate_components=["prompt"],
        accepted_component_counts={"prompt": 1},
        config=cfg_auto,
    )
    self.assertTrue(g_cheaper.passed)
    self.assertEqual(g_cheaper.admissibility_branch, "within_noise_band")

    # 3. `total_tokens` (`policy_tokens + subagent_tokens`) is enforced in `delta_C`
    cand_subagent_heavy = []
    for i in range(10):
      for s in (0, 1):
        # +0.15 score (`0.50 -> 0.65`, above `delta = 0.10`), allowed_delta_c = 0.10 + 5.0 * 0.15 = +0.85,
        # policy_tokens stays 1000, but subagent_tokens = 4000 (`total_tokens = 5000`, `delta_C = +4.0`)!
        rew = 1.0 if (i < 6 or (i == 6 and s == 0)) else 0.0
        tr = _traj(f"t{i}", "H3", s, rew, tokens=1000)
        tr.subagent_tokens = 4000
        tr.total_tokens = 5000
        cand_subagent_heavy.append(tr)

    g_sub = compute_rrsi_acceptance_gate(
        inc_20,
        cand_subagent_heavy,
        s_star=0.50,
        candidate_components=["context_mgmt"],
        accepted_component_counts={},
        config=cfg_auto,
    )
    self.assertFalse(g_sub.passed)
    self.assertEqual(g_sub.admissibility_branch, "rejected_cost_growth")
    self.assertAlmostEqual(g_sub.delta_c, 4.0, places=3)

  def test_pilot_2k_null_calibration_and_checkpoint_persistence(self) -> None:
    harness = load_harness_plugin(TERMINUS2_DIR)
    train_tasks = load_tasks_from_dir(REPO_ROOT / "tasks" / "sample_suite" / "train")

    # 1. 10 tasks x 4 seeds (`2k`, `k=2`): 4 mixed-variance tasks, 3 always-pass, 3 always-fail
    pilot_trajs: list[TrajectoryRecord] = []
    for i in range(10):
      for s in range(4):
        if i < 3:
          rew = 1.0
        elif i < 7:
          rew = 1.0 if s in (0, 2) else 0.0
        else:
          rew = 0.0
        pilot_trajs.append(_traj(f"task_{i:02d}", "H0", s, rew, tokens=1200))

    cal = calibrate_noise_band_delta(
        pilot_trajs, eval_seeds_k=2, quantile=0.90, n_splits=500, seed=42
    )
    self.assertTrue(cal["sufficient_pilot_seeds"])
    self.assertEqual(cal["n_trials_eval"], 20)
    self.assertEqual(cal["delta_floor_2_over_n_trials"], 0.1)
    self.assertGreaterEqual(cal["calibrated_delta"], 0.1)
    self.assertEqual(cal["recommended_beta1"], 5.0)
    self.assertEqual(cal["num_mixed_variance_tasks"], 4)

    # 2. Checkpoint save/restore of `delta`, `delta_null_quantile`, `beta0`, `beta1`, `analyst_cache`,
    # plus `require_calibrated_delta=True` enforcement & auto-loading of `pilot_calibration.json`
    with tempfile.TemporaryDirectory() as tmp:
      work_dir = Path(tmp) / "ckpt_exp"
      responder = SimulatedTieredGeminiResponder()
      router = GeminiTieredRouter(
          config=GeminiModelConfig(api_key=None),
          simulated_responder=responder,
      )
      executor = TrialExecutor(
          harness=harness,
          rollout_llm=router.scoped_provider("flash"),
          use_docker=False,
          allow_host_fallback=True,
          allowed_runs_root=work_dir / "runs",
      )
      opt = RRSIHarnessOptimizer(
          harness=harness,
          router=router,
          executor=executor,
          config=RRSIRegularizationConfig(
              noise_band_delta=0.125,
              delta_null_quantile=0.90,
              cost_base_allowance_beta0=0.12,
              cost_gain_slope_beta1=6.5,
          ),
          work_dir=work_dir,
      )
      h0 = opt.create_initial_state(harness.default_editable_dir, version="H0")
      opt.archive = [h0]
      opt.analyst_cache["H0:dummyhash"] = {"cross_task_patterns": ["cached"]}
      ckpt_path = opt.save_checkpoint(round_idx=1, champion=h0)

      # Load into a fresh optimizer configured with different defaults -> checkpoint values must win!
      opt_restored = RRSIHarnessOptimizer(
          harness=harness,
          router=router,
          executor=executor,
          config=RRSIRegularizationConfig(),
          work_dir=work_dir,
      )
      completed_r, inc_restored = opt_restored.load_checkpoint(ckpt_path)
      self.assertEqual(completed_r, 1)
      self.assertEqual(inc_restored.version, "H0")
      self.assertEqual(opt_restored.config.noise_band_delta, 0.125)
      self.assertEqual(opt_restored.config.delta_null_quantile, 0.90)
      self.assertEqual(opt_restored.config.cost_base_allowance_beta0, 0.12)
      self.assertEqual(opt_restored.config.cost_gain_slope_beta1, 6.5)
      self.assertEqual(
          opt_restored.analyst_cache.get("H0:dummyhash"),
          {"cross_task_patterns": ["cached"]},
      )

      # Live `require_calibrated_delta=True` fails loudly without pilot calibration...
      uncal_dir = Path(tmp) / "uncal_exp"
      opt_uncal = RRSIHarnessOptimizer(
          harness=harness,
          router=router,
          executor=TrialExecutor(
              harness=harness,
              rollout_llm=router.scoped_provider("flash"),
              use_docker=False,
              allow_host_fallback=True,
              allowed_runs_root=uncal_dir / "runs",
          ),
          config=RRSIRegularizationConfig(total_rounds=1, candidates_per_round_m=1),
          work_dir=uncal_dir,
      )
      with self.assertRaises(ValueError):
        opt_uncal.evolve(
            train_tasks=train_tasks[:1],
            num_iterations=1,
            selection_seeds=(0,),
            run_final_test=False,
            require_calibrated_delta=True,
        )

      # ...refuses to start if `pilot.eval_seeds_k` (2) mismatches `len(selection_seeds)` (1)
      # unless `--noise-band-delta` (`delta_explicitly_set=True`) is passed...
      (uncal_dir / "pilot_calibration.json").write_text(
          json.dumps(cal, indent=2), encoding="utf-8"
      )
      opt_uncal.config.cost_gain_slope_beta1 = 2.0
      with self.assertRaises(ValueError) as mismatch_ctx:
        opt_uncal.evolve(
            train_tasks=train_tasks[:1],
            num_iterations=1,
            selection_seeds=(0,),
            run_final_test=False,
            require_calibrated_delta=True,
        )
      self.assertIn("eval_seeds_k=2", str(mismatch_ctx.exception))

      # ...and succeeds automatically when `len(selection_seeds)` matches `eval_seeds_k=2`!
      champ, _ = opt_uncal.evolve(
          train_tasks=train_tasks[:1],
          num_iterations=1,
          selection_seeds=(0, 1),
          run_final_test=False,
          require_calibrated_delta=True,
      )
      self.assertEqual(opt_uncal.config.noise_band_delta, cal["calibrated_delta"])
      self.assertIn(champ.version, ("H0", "H1"))

  def test_cache_fingerprint_invalidation_and_fresh_wipe(self) -> None:
    harness = load_harness_plugin(TERMINUS2_DIR)
    train_tasks = load_tasks_from_dir(REPO_ROOT / "tasks" / "sample_suite" / "train")[:1]

    with tempfile.TemporaryDirectory() as tmp:
      work_dir = Path(tmp) / "cache_exp"
      responder = SimulatedTieredGeminiResponder()
      router = GeminiTieredRouter(
          config=GeminiModelConfig(api_key=None),
          simulated_responder=responder,
      )
      executor = TrialExecutor(
          harness=harness,
          rollout_llm=router.scoped_provider("flash"),
          use_docker=False,
          allow_host_fallback=True,
          allowed_runs_root=work_dir / "runs",
      )
      opt = RRSIHarnessOptimizer(
          harness=harness,
          router=router,
          executor=executor,
          config=RRSIRegularizationConfig(
              total_rounds=1,
              candidates_per_round_m=1,
              cost_gain_slope_beta1=2.0,
              reuse_cached_trials=True,
          ),
          work_dir=work_dir,
      )
      h0 = opt.create_initial_state(harness.default_editable_dir, version="H0")
      fp_initial = opt.compute_trial_cache_fingerprint(h0)

      # 1st evaluation runs rollout; 2nd identical evaluation hits cache (0 new calls)
      opt.evaluate_cohort(h0, train_tasks, split_tag="train", seeds=(0,))
      calls_after_first = len(router.call_history)
      opt.evaluate_cohort(h0, train_tasks, split_tag="train", seeds=(0,))
      self.assertEqual(len(router.call_history), calls_after_first)

      # Changing `max_turns_per_trial` invalidates cache fingerprint -> re-runs trial!
      opt.config.max_turns_per_trial = 25
      fp_turns = opt.compute_trial_cache_fingerprint(h0)
      self.assertNotEqual(fp_initial, fp_turns)
      opt.evaluate_cohort(h0, train_tasks, split_tag="train", seeds=(0,))
      self.assertGreater(len(router.call_history), calls_after_first)

      # Mutating an editable file in-place also invalidates cache fingerprint -> re-runs trial!
      calls_after_turns = len(router.call_history)
      prompt_file = h0.editable_dir / "1_prompt" / "system_prompt.txt"
      prompt_file.write_text(
          prompt_file.read_text(encoding="utf-8") + "\n# mutated comment\n",
          encoding="utf-8",
      )
      self.assertNotEqual(fp_turns, opt.compute_trial_cache_fingerprint(h0))
      opt.evaluate_cohort(h0, train_tasks, split_tag="train", seeds=(0,))
      self.assertGreater(len(router.call_history), calls_after_turns)

      # Run 1 round to populate `rounds/`, `diffs/`, `checkpoints/`, `champion_editable/`, `audit_log.jsonl`,
      # plus place a stale marker inside `runs/` and `rounds/round_99`, then verify `fresh=True` wipes all of them!
      opt.evolve(
          train_tasks=train_tasks,
          num_iterations=1,
          selection_seeds=(0,),
          run_final_test=False,
      )
      stale_marker = work_dir / "rounds" / "round_99" / "stale.txt"
      stale_marker.parent.mkdir(parents=True, exist_ok=True)
      stale_marker.write_text("stale", encoding="utf-8")
      stale_run = work_dir / "runs" / "stale_trial" / "trajectory.json"
      stale_run.parent.mkdir(parents=True, exist_ok=True)
      stale_run.write_text("{}", encoding="utf-8")

      opt.evolve(
          train_tasks=train_tasks,
          num_iterations=1,
          selection_seeds=(0,),
          run_final_test=False,
          fresh=True,
      )
      self.assertFalse(stale_marker.exists())
      self.assertFalse(stale_run.exists())
      self.assertEqual(len(opt.audit_log), 1)

  def test_noop_rejection_clean_ledger_round_robin_failures_history_summary_and_leakage_scan(
      self,
  ) -> None:
    harness = load_harness_plugin(TERMINUS2_DIR)
    train_tasks = load_tasks_from_dir(REPO_ROOT / "tasks" / "sample_suite" / "train")[:1]

    # 1. Round-robin failure list covers 100% of 10 failing tasks and rotates seed 0 -> seed 1 across rounds
    ten_task_failures = [
        _traj(f"fail_task_{i:02d}", "H0", s, 0.0, tokens=900)
        for i in range(10)
        for s in (0, 1)
    ]
    r1_summaries = RRSIHarnessOptimizer._select_round_robin_failure_summaries(
        ten_task_failures, round_idx=1
    )
    r2_summaries = RRSIHarnessOptimizer._select_round_robin_failure_summaries(
        ten_task_failures, round_idx=2
    )
    self.assertEqual(len(r1_summaries), 10)
    self.assertTrue(all(item["seed"] == 0 for item in r1_summaries))
    self.assertEqual(len(r2_summaries), 10)
    self.assertTrue(all(item["seed"] == 1 for item in r2_summaries))

    # 2. Boundary-aware leakage scan ignores generic stopwords (`program.py`, `sqlite`, `summary.json`)
    # and short bare words inside English words (`poly` inside `polynomial`), while catching real leaks
    synthetic_tasks = [
        TaskSpec(
            task_id="poly-solver",
            instruction="Solve polynomial.",
            task_dir=REPO_ROOT,
            tests_dir=REPO_ROOT,
            verify_script=REPO_ROOT / "README.md",
            leak_tokens=("program.py", "sqlite", "summary.json", "poly", "/api/v1/auth", "calc_metrics.py"),
        )
    ]
    with tempfile.TemporaryDirectory() as tmp:
      clean_dir = Path(tmp) / "clean_edit"
      harness.clone_editable_dir(harness.default_editable_dir, clean_dir)
      (clean_dir / "1_prompt" / "system_prompt.txt").write_text(
          "Task: {instruction}\nState: {terminal_state}\n"
          "Tip: check polynomial edge cases, sqlite databases, summary.json, and program.py.",
          encoding="utf-8",
      )
      self.assertEqual(
          deterministic_leakage_scan(harness, clean_dir, synthetic_tasks), []
      )

      leaked_dir = Path(tmp) / "leaked_edit"
      harness.clone_editable_dir(clean_dir, leaked_dir)
      (leaked_dir / "2_control_flow" / "completion_gate.txt").write_text(
          "{terminal_output}\nCheck /api/v1/auth and calc_metrics.py.",
          encoding="utf-8",
      )
      self.assertEqual(
          deterministic_leakage_scan(harness, leaked_dir, synthetic_tasks),
          ["/api/v1/auth", "calc_metrics.py"],
      )

      # 3. Pre-rollout No-Op rejection (`edited_loci: []`) skips rollout, sets `rejected_noop`,
      # and keeps `edit_history` (`L_t`) and `untried_u_t` 100% clean!
      def noop_responder(tier, model_name, prompt, call_tag="general", **kwargs):
        del tier, model_name, prompt, kwargs
        if call_tag.startswith("analyze:"):
          return json.dumps({
              "cross_task_patterns": ["premature exit"],
              "recommended_focus_components": ["control_flow"],
              "task_diagnoses": [],
          })
        if call_tag.startswith("propose:"):
          return json.dumps({
              "mutation_summary": "No changes needed",
              "edited_loci": [],
              "updates": {},
          })
        return json.dumps({
            "analysis": "noop",
            "plan": "exit",
            "commands": [],
            "task_complete": True,
        })

      work_dir = Path(tmp) / "noop_exp"
      router = GeminiTieredRouter(
          config=GeminiModelConfig(api_key=None),
          simulated_responder=noop_responder,
      )
      opt = RRSIHarnessOptimizer(
          harness=harness,
          router=router,
          executor=TrialExecutor(
              harness=harness,
              rollout_llm=router.scoped_provider("flash"),
              use_docker=False,
              allow_host_fallback=True,
              allowed_runs_root=work_dir / "runs",
          ),
          config=RRSIRegularizationConfig(total_rounds=1, candidates_per_round_m=1),
          work_dir=work_dir,
      )
      champ, _ = opt.evolve(
          train_tasks=train_tasks,
          num_iterations=1,
          selection_seeds=(0,),
          run_final_test=False,
      )
      self.assertEqual(champ.version, "H0")
      self.assertEqual(opt.audit_log[0].outcome_category, "rejected_noop")
      self.assertEqual(opt.audit_log[0].num_valid_pairs, 0)
      self.assertEqual(opt.edit_history, [])
      _, untried_u_t, unproductive_b_t = opt.compute_stall_and_exploration_state(2)
      self.assertEqual(len(untried_u_t), 5)
      self.assertEqual(unproductive_b_t, [])

      # 4. Per-component older history summarization (`15` measured records -> `10` recent + `5` older summarized)
      for idx in range(1, 16):
        comp = "prompt" if idx <= 3 else ("skill" if idx <= 5 else "control_flow")
        opt.edit_history.append(
            EditHistoryRecord(
                round_idx=idx,
                candidate_version=f"H{idx}",
                component=comp,
                locus="system_prompt" if comp == "prompt" else "completion_gate",
                hypothesis=f"Hypothesis #{idx} for {comp}",
                diff_summary="diff",
                delta_s=0.10 if idx == 2 else -0.05,
                delta_c=0.02,
                accepted=1 if idx == 2 else 0,
                rejection_category="accepted" if idx == 2 else "rejected_within_noise_band",
                measured=True,
            )
        )
      recent_10, older_summary, pre_warnings = opt._format_history_for_proposer(
          recent_limit=10
      )
      self.assertEqual(len(recent_10), 10)
      self.assertEqual(recent_10[0]["candidate"], "H6")
      self.assertEqual(recent_10[-1]["candidate"], "H15")
      self.assertEqual(set(older_summary.keys()), {"prompt", "skill"})
      self.assertEqual(older_summary["prompt"]["attempts"], 3)
      self.assertEqual(older_summary["prompt"]["accepted"], 1)
      self.assertEqual(older_summary["prompt"]["best_delta_S"], 0.10)
      self.assertEqual(older_summary["skill"]["attempts"], 2)
      self.assertEqual(older_summary["skill"]["accepted"], 0)
      self.assertEqual(len(pre_warnings), 1)
      self.assertEqual(pre_warnings[0]["category"], "rejected_noop")

  def test_analyst_digest_format_context_overflow_trial_and_infra_abort_ledger(
      self,
  ) -> None:
    harness = load_harness_plugin(TERMINUS2_DIR)
    train_tasks = load_tasks_from_dir(REPO_ROOT / "tasks" / "sample_suite" / "train")

    # 1. Analyst per-trial digest: first 2 + last 6 turns, 150-char plan, <=3 cmds, 200-char terminal snippet
    captured_analyst_prompts: list[str] = []

    def analyst_spy_responder(tier, model_name, prompt, call_tag="general", **kwargs):
      del tier, model_name, kwargs
      if call_tag.startswith("analyze:"):
        captured_analyst_prompts.append(prompt)
        return json.dumps({
            "cross_task_patterns": ["looping at end"],
            "recommended_focus_components": ["control_flow"],
            "task_diagnoses": [],
        })
      return json.dumps({"ok": True})

    steps_12 = [
        RolloutStep(
            turn_idx=t,
            analysis="a",
            plan=f"TURN_{t}_PLAN_" + ("P" * 200),
            commands=[
                {"keystrokes": f"cmd_{t}_{k}\n", "duration": 0.1}
                for k in range(5)
            ],
            raw_terminal_output="",
            intercepted_terminal_output=("X" * 250) + f"_TAIL_T{t}",
            requested_complete=(t == 12),
            prompt_tokens=100,
            completion_tokens=20,
            thoughts_tokens=0,
            total_tokens=120,
        )
        for t in range(1, 13)
    ]
    long_fail = _traj("long_task", "H0", 0, 0.0, tokens=1440)
    long_fail.total_turns = 12
    long_fail.steps = steps_12

    with tempfile.TemporaryDirectory() as tmp:
      work_dir = Path(tmp) / "analyst_exp"
      router = GeminiTieredRouter(
          config=GeminiModelConfig(api_key=None),
          simulated_responder=analyst_spy_responder,
      )
      opt = RRSIHarnessOptimizer(
          harness=harness,
          router=router,
          executor=TrialExecutor(
              harness=harness,
              rollout_llm=router.scoped_provider("flash"),
              use_docker=False,
              allow_host_fallback=True,
              allowed_runs_root=work_dir / "runs",
          ),
          work_dir=work_dir,
      )
      h0 = opt.create_initial_state(harness.default_editable_dir, version="H0")
      opt.analyze_evolve_trajectories(h0, [long_fail], round_idx=1)
      self.assertEqual(len(captured_analyst_prompts), 1)
      digest_json_str = captured_analyst_prompts[0].split(
          "representative trials):\n", 1
      )[1].split("\n\nReturn JSON", 1)[0]
      digests = json.loads(digest_json_str)
      trace = digests[0]["step_trace"]
      # 2 first + 1 omitted marker (`3..6`) + 6 last = 9 items
      self.assertEqual(len(trace), 9)
      self.assertEqual(trace[0]["turn"], 1)
      self.assertEqual(trace[1]["turn"], 2)
      self.assertEqual(trace[2], {"omitted_turns": "3..6"})
      self.assertEqual([item["turn"] for item in trace[3:]], [7, 8, 9, 10, 11, 12])
      self.assertEqual(len(trace[-1]["plan"]), 150)
      self.assertEqual(len(trace[-1]["commands"]), 3)
      self.assertEqual(len(trace[-1]["terminal_snippet"]), 200)
      self.assertTrue(trace[-1]["terminal_snippet"].endswith("_TAIL_T12"))

      # 2. Rollout context overflow -> failed trial (`reward=0.0, infra_error=False, hit_token_cap=True`), NOT retried!
      overflow_rollout_calls = 0

      def overflow_responder(tier, model_name, prompt, call_tag="general", **kwargs):
        nonlocal overflow_rollout_calls
        del tier, model_name, prompt, kwargs
        if call_tag.startswith("rollout:"):
          overflow_rollout_calls += 1
          raise LLMContextOverflowError("Prompt exceeded 128k input limit")
        return json.dumps({"ok": True})

      ov_dir = Path(tmp) / "ov_exp"
      ov_router = GeminiTieredRouter(
          config=GeminiModelConfig(api_key=None),
          simulated_responder=overflow_responder,
      )
      ov_opt = RRSIHarnessOptimizer(
          harness=harness,
          router=ov_router,
          executor=TrialExecutor(
              harness=harness,
              rollout_llm=ov_router.scoped_provider("flash"),
              use_docker=False,
              allow_host_fallback=True,
              allowed_runs_root=ov_dir / "runs",
          ),
          config=RRSIRegularizationConfig(per_task_infra_retries=2),
          work_dir=ov_dir,
      )
      ov_state = ov_opt.create_initial_state(
          harness.default_editable_dir, version="H0"
      )
      ov_recs = ov_opt.evaluate_cohort(
          ov_state, train_tasks[:1], split_tag="train", seeds=(0,)
      )
      self.assertEqual(len(ov_recs), 1)
      self.assertFalse(ov_recs[0].passed)
      self.assertEqual(ov_recs[0].reward, 0.0)
      self.assertFalse(ov_recs[0].infra_error)
      self.assertTrue(ov_recs[0].hit_token_cap)
      # Must NOT be retried by `per_task_infra_retries=2`! (Only 2 calls inside the 1 trial:
      # initial rollout + upstream overflow fallback attempt, NOT 3x trial retries.)
      self.assertEqual(overflow_rollout_calls, 2)

      # 3. `rejected_infra_abort` (even when `num_valid_pairs > 0`) must NOT pollute `edit_history` (`L_t`)!
      def infra_abort_responder(tier, model_name, prompt, call_tag="general", **kwargs):
        del tier, model_name, prompt, kwargs
        if call_tag.startswith("analyze:"):
          return json.dumps({
              "cross_task_patterns": ["ok"],
              "recommended_focus_components": ["control_flow"],
              "task_diagnoses": [],
          })
        if call_tag.startswith("propose:"):
          return json.dumps({
              "mutation_summary": "Valid gate tweak during partial API outage",
              "edited_loci": ["completion_gate"],
              "updates": {
                  "completion_gate": "{terminal_output}\nConfirm output before true."
              },
          })
        if call_tag.startswith("critic:"):
          return json.dumps({"leakage_score": 0.0, "reasons": "clean"})
        # Candidate H1 experiences infra errors on 2 of 3 tasks (`66.7% > 20%`, `num_valid_pairs = 1 > 0`)
        if call_tag.startswith("rollout:") and "ini_to_json" not in call_tag:
          # Only fail candidate H1 (identified in prompt by `"Confirm output before true."` or turn > 0)
          pass
        return json.dumps({
            "analysis": "noop",
            "plan": "done",
            "commands": [],
            "task_complete": True,
        })

      abort_dir = Path(tmp) / "abort_exp"
      abort_router = GeminiTieredRouter(
          config=GeminiModelConfig(api_key=None),
          simulated_responder=infra_abort_responder,
      )
      abort_opt = RRSIHarnessOptimizer(
          harness=harness,
          router=abort_router,
          executor=TrialExecutor(
              harness=harness,
              rollout_llm=abort_router.scoped_provider("flash"),
              use_docker=False,
              allow_host_fallback=True,
              allowed_runs_root=abort_dir / "runs",
          ),
          config=RRSIRegularizationConfig(
              total_rounds=1,
              candidates_per_round_m=1,
              per_task_infra_retries=0,
              max_infra_error_rate=0.20,
          ),
          work_dir=abort_dir,
      )
      orig_eval = abort_opt.evaluate_cohort

      def patched_eval(state, tasks, split_tag, seeds=(0,)):
        if state.version == "H0":
          return orig_eval(state, tasks, split_tag, seeds=seeds)
        # Candidate H1: 1 valid pair + 2 infra_error pairs -> `num_valid_pairs=1`, `infra_abort=True`
        return [
            _traj(tasks[0].task_id, state.version, 0, 1.0, tokens=1000, infra_error=False),
            _traj(tasks[1].task_id, state.version, 0, 0.0, tokens=0, infra_error=True),
            _traj(tasks[2].task_id, state.version, 0, 0.0, tokens=0, infra_error=True),
        ]

      abort_opt.evaluate_cohort = patched_eval  # type: ignore[method-assign]
      abort_opt.evolve(
          train_tasks=train_tasks,
          num_iterations=1,
          selection_seeds=(0,),
          run_final_test=False,
      )
      self.assertEqual(abort_opt.audit_log[0].outcome_category, "rejected_infra_error")
      self.assertEqual(abort_opt.audit_log[0].num_valid_pairs, 1)
      # Must NOT enter `L_t` (`edit_history`) despite `num_valid_pairs == 1`!
      self.assertEqual(abort_opt.edit_history, [])


if __name__ == "__main__":
  unittest.main()
