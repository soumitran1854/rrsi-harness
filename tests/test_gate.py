"""Unit & Monte Carlo Statistical Power Tests for RRSI Algorithm 1 & 2 (`test_gate.py`)."""

from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
import unittest

from rrsi_exp.gemini_tiered_client import (
    GeminiModelConfig,
    GeminiTieredRouter,
    LLMInfrastructureError,
    LLMResponseValidationError,
)
from rrsi_exp.rrsi_optimizer import (
    RRSIHarnessOptimizer,
    RRSIRegularizationConfig,
    calibrate_noise_band_delta,
    compute_cosine_edit_budget,
    compute_paired_bootstrap_ci,
    compute_rrsi_acceptance_gate,
)
from rrsi_exp.terminus2_local_harness import (
    SkillDocument,
    TerminalBenchTask,
    Terminus2HarnessConfig,
    Terminus2LocalRunner,
    TrajectoryRecord,
)
from rrsi_exp.testing.simulator import SimulatedTieredGeminiResponder


def _make_traj(
    task_id: str,
    version: str,
    seed: int,
    reward: float,
    tokens: int = 2000,
    infra_error: bool = False,
) -> TrajectoryRecord:
  return TrajectoryRecord(
      task_id=task_id,
      harness_version=version,
      seed=seed,
      passed=(reward >= 1.0 and not infra_error),
      reward=0.0 if infra_error else float(reward),
      verification_message="ok" if not infra_error else "INFRA_ERROR",
      total_turns=2,
      policy_tokens=tokens,
      summarizer_tokens=0,
      total_tokens=tokens,
      infra_error=infra_error,
  )


class RRSIGateAndScheduleTests(unittest.TestCase):
  """Verifies RRSI Algorithm 1 & 2, gate statistical power, and anti-gaming guards."""

  def test_cosine_edit_budget_schedule_long_and_short_runs(self) -> None:
    """[P0 #4] Verifies cosine schedule anneals b_max=4 -> b_min=1 on both T=20 and T=5."""
    budgets_20 = [
        compute_cosine_edit_budget(r, total_rounds=20, b_min=1, b_max=4)
        for r in range(1, 21)
    ]
    self.assertEqual(budgets_20[0], 4)
    self.assertEqual(budgets_20[-1], 1)
    for a, b in zip(budgets_20, budgets_20[1:]):
      self.assertGreaterEqual(a, b)

    # Short 5-round run must also anneal from 4 down to 1: [4, 3, 2, 1, 1]
    budgets_5 = [
        compute_cosine_edit_budget(r, total_rounds=5, b_min=1, b_max=4)
        for r in range(1, 6)
    ]
    self.assertEqual(budgets_5, [4, 3, 2, 1, 1])

  def test_proposer_cannot_game_structural_novelty_via_targeted_components(self) -> None:
    """[P0 #1] Verifies self-reported targeted_components cannot inflate nu_t(H')."""
    captured_prompts: list[str] = []

    def fake_responder(tier, model_name, prompt, system_instruction=None, call_tag="general", seed=None):
      captured_prompts.append(prompt)
      # Proposer edits `skills` (or `completion_gate_prompt`) and tries to claim
      # "memory", "client_tool", and "subagent" in `targeted_components`.
      return json.dumps({
          "mutation_summary": "Attempt to claim memory/subagent novelty while editing skills.",
          "targeted_components": ["skill", "memory", "client_tool", "subagent"],
          "edited_loci": ["skills"],
          "skills": [{
              "name": "gen-verify",
              "description": "General check",
              "body_markdown": "Run ls -la",
          }],
      })

    with tempfile.TemporaryDirectory() as tmpdir:
      work_dir = Path(tmpdir)
      router = GeminiTieredRouter(
          config=GeminiModelConfig(api_key=None),
          simulated_responder=fake_responder,
      )
      runner = Terminus2LocalRunner(
          router=router,
          use_docker=False,
          allow_host_fallback=True,
          allowed_runs_root=work_dir / "runs",
      )
      opt = RRSIHarnessOptimizer(router=router, runner=runner, work_dir=work_dir)
      h0 = Terminus2HarnessConfig(
          version="H0",
          skills=[SkillDocument(name="init-skill", description="Init", body_markdown="Body")],
      )
      cand = opt.propose_candidate(
          parent=h0,
          evolve_trajectories=[],
          round_idx=1,
          candidate_slot=1,
          new_version="H1",
          b_t=1,
          sigma_t=0,
          untried_u_t=[],
          unproductive_b_t=[],
      )
      # edited_components must ONLY contain ["skill"] (from 1-to-1 LOCUS_TO_RRSI_COMPONENT),
      # ignoring self-reported "memory", "client_tool", "subagent"!
      self.assertEqual(cand.edited_loci, ["skills"])
      self.assertEqual(cand.edited_components, ["skill"])

      # Once "skill" has been accepted once (count=1), editing `skills` again must have nu_t = 0!
      inc = [_make_traj(f"t_{i}", "H0", 0, 0.5, tokens=2000) for i in range(5)]
      cand_trajs = [_make_traj(f"t_{i}", "H1", 0, 0.5, tokens=2050) for i in range(5)]
      gate = compute_rrsi_acceptance_gate(
          incumbent_trajs=inc,
          candidate_trajs=cand_trajs,
          s_star=0.5,
          candidate_components=cand.edited_components,
          accepted_component_counts={"skill": 1},
          config=RRSIRegularizationConfig(noise_band_delta=0.017),
      )
      self.assertEqual(gate.structural_novelty_nu, 0)
      self.assertFalse(gate.passed)

  def test_propose_candidate_shows_all_five_loci_and_applies_only_declared_edited_loci(self) -> None:
    """[P0 #3 & P0 #5] Verifies all 5 parent loci are shown and only declared edited_loci[:b_t] are applied."""
    captured_proposer_prompts: list[str] = []

    def fake_responder(tier, model_name, prompt, system_instruction=None, call_tag="general", seed=None):
      captured_proposer_prompts.append(prompt)
      # Proposer declares `edited_loci: ["summarization_prompt"]` under budget b_t=1,
      # but also echoes a modified `completion_gate_prompt` and `system_prompt_template`.
      # Because `completion_gate_prompt` is NOT in `edited_loci[:1]`, it must NOT be applied!
      return json.dumps({
          "mutation_summary": "Update summarization prompt only.",
          "targeted_components": ["context_mgmt"],
          "edited_loci": ["summarization_prompt", "completion_gate_prompt"],
          "completion_gate_prompt": "MODIFIED GATE THAT SHOULD NOT BE APPLIED {terminal_output}",
          "summarization_prompt": "NEW SUMMARIZATION PROMPT: {history}",
          "system_prompt_template": "MODIFIED SYSTEM PROMPT {instruction} {terminal_state} {skills_section}",
      })

    with tempfile.TemporaryDirectory() as tmpdir:
      work_dir = Path(tmpdir)
      router = GeminiTieredRouter(
          config=GeminiModelConfig(api_key=None),
          simulated_responder=fake_responder,
      )
      runner = Terminus2LocalRunner(
          router=router,
          use_docker=False,
          allow_host_fallback=True,
          allowed_runs_root=work_dir / "runs",
      )
      opt = RRSIHarnessOptimizer(router=router, runner=runner, work_dir=work_dir)
      parent = Terminus2HarnessConfig(
          version="H0",
          skills=[
              SkillDocument(
                  name="parent-skill-alpha",
                  description="Alpha skill description",
                  body_markdown="UNIQUE_SKILL_BODY_MARKER_123",
              )
          ],
      )
      cand = opt.propose_candidate(
          parent=parent,
          evolve_trajectories=[],
          round_idx=1,
          candidate_slot=1,
          new_version="H1",
          b_t=1,
          sigma_t=0,
          untried_u_t=[],
          unproductive_b_t=[],
      )
      # P0 #5: Verify all 5 parent loci were included in the Proposer prompt
      sent_prompt = captured_proposer_prompts[0]
      self.assertIn("1. system_prompt_template:", sent_prompt)
      self.assertIn("2. completion_gate_prompt:", sent_prompt)
      self.assertIn("3. summarization_prompt:", sent_prompt)
      self.assertIn("4. observation_interceptor_code:", sent_prompt)
      self.assertIn("5. skills:", sent_prompt)
      self.assertIn("UNIQUE_SKILL_BODY_MARKER_123", sent_prompt)

      # P0 #3: With b_t=1 and edited_loci=["summarization_prompt", "completion_gate_prompt"],
      # ONLY "summarization_prompt" (the first declared locus within b_t=1) is applied!
      self.assertEqual(cand.edited_loci, ["summarization_prompt"])
      self.assertEqual(cand.edited_components, ["context_mgmt"])
      self.assertEqual(cand.summarization_prompt, "NEW SUMMARIZATION PROMPT: {history}")
      self.assertEqual(cand.completion_gate_prompt, parent.completion_gate_prompt)
      self.assertEqual(cand.system_prompt_template, parent.system_prompt_template)

  def test_model_validation_failure_scored_as_zero_while_infra_error_excluded(self) -> None:
    """[P1 #1] Verifies LLMResponseValidationError (MAX_TOKENS/bad JSON) is scored as 0.0 (infra_error=False)."""
    task = TerminalBenchTask(
        task_id="dummy_task",
        instruction="Echo ok",
        setup_fn=lambda ws: None,
        verifier_test_sh="#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
    )

    def validation_failing_responder(tier, model_name, prompt, system_instruction=None, call_tag="general", seed=None):
      raise LLMResponseValidationError("Response truncated (finishReason='MAX_TOKENS')")

    def infra_failing_responder(tier, model_name, prompt, system_instruction=None, call_tag="general", seed=None):
      raise LLMInfrastructureError("HTTP 503 Service Unavailable after retries")

    with tempfile.TemporaryDirectory() as tmpdir:
      runs_root = Path(tmpdir) / "runs"
      runs_root.mkdir(parents=True)
      h0 = Terminus2HarnessConfig(version="H0", max_turns=2)

      # 1. LLMResponseValidationError -> infra_error=False, passed=False, reward=0.0
      router_val = GeminiTieredRouter(
          config=GeminiModelConfig(api_key=None, max_retries=0),
          simulated_responder=validation_failing_responder,
      )
      runner_val = Terminus2LocalRunner(
          router=router_val,
          use_docker=False,
          allow_host_fallback=True,
          allowed_runs_root=runs_root,
      )
      rec_val = runner_val.run_trial(h0, task, runs_root / "val_fail_trial", seed=0)
      self.assertFalse(rec_val.infra_error)
      self.assertFalse(rec_val.passed)
      self.assertEqual(rec_val.reward, 0.0)
      self.assertIn("MODEL_VALIDATION_FAILURE", rec_val.verification_message)

      # 2. LLMInfrastructureError -> infra_error=True (excluded from gate)
      router_inf = GeminiTieredRouter(
          config=GeminiModelConfig(api_key=None, max_retries=0),
          simulated_responder=infra_failing_responder,
      )
      runner_inf = Terminus2LocalRunner(
          router=router_inf,
          use_docker=False,
          allow_host_fallback=True,
          allowed_runs_root=runs_root,
      )
      rec_inf = runner_inf.run_trial(h0, task, runs_root / "infra_fail_trial", seed=0)
      self.assertTrue(rec_inf.infra_error)
      self.assertFalse(rec_inf.passed)
      self.assertEqual(rec_inf.reward, 0.0)

  def test_rrsi_gate_above_and_within_noise_band_rules(self) -> None:
    """Verifies RRSI Algorithm 2 stability floor, cost rule (Eq. 7), and fallback rule (Eq. 17)."""
    cfg = RRSIRegularizationConfig(noise_band_delta=0.017)
    inc = [_make_traj(f"t_{i}", "H0", s, 0.5, tokens=2000) for i in range(10) for s in (0, 1)]

    # 1. Gain +0.10 > delta=0.017 with +20% token growth -> PASS
    cand_good = [
        _make_traj(f"t_{i}", "H1", s, 1.0 if i < 6 else 0.0, tokens=2400)
        for i in range(10)
        for s in (0, 1)
    ]
    res_good = compute_rrsi_acceptance_gate(
        incumbent_trajs=inc,
        candidate_trajs=cand_good,
        s_star=0.5,
        candidate_components=["control_flow"],
        accepted_component_counts={"control_flow": 1},
        config=cfg,
    )
    self.assertTrue(res_good.passed)
    self.assertEqual(res_good.admissibility_branch, "above_noise_band")
    self.assertAlmostEqual(res_good.delta_s, 0.10, places=4)

    # 2. Zero score change (delta_S=0 <= delta), +15% token cost, no novel structural component -> REJECT
    cand_bloat = [
        _make_traj(f"t_{i}", "H2", s, 0.5, tokens=2300)
        for i in range(10)
        for s in (0, 1)
    ]
    res_bloat = compute_rrsi_acceptance_gate(
        incumbent_trajs=inc,
        candidate_trajs=cand_bloat,
        s_star=0.5,
        candidate_components=["control_flow"],
        accepted_component_counts={"control_flow": 1},
        config=cfg,
    )
    self.assertFalse(res_bloat.passed)
    self.assertEqual(res_bloat.admissibility_branch, "rejected_within_noise_band")

    # 3. Zero score change (delta_S=0 <= delta), -15% token savings -> PASS within noise band!
    cand_cheaper = [
        _make_traj(f"t_{i}", "H3", s, 0.5, tokens=1700)
        for i in range(10)
        for s in (0, 1)
    ]
    res_cheaper = compute_rrsi_acceptance_gate(
        incumbent_trajs=inc,
        candidate_trajs=cand_cheaper,
        s_star=0.5,
        candidate_components=["control_flow"],
        accepted_component_counts={"control_flow": 1},
        config=cfg,
    )
    self.assertTrue(res_cheaper.passed)
    self.assertEqual(res_cheaper.admissibility_branch, "within_noise_band")

    # 4. Zero score change (delta_S=0 <= delta), introduces unused structural component ("skill") -> PASS!
    cand_novel = [
        _make_traj(f"t_{i}", "H4", s, 0.5, tokens=2050)
        for i in range(10)
        for s in (0, 1)
    ]
    res_novel = compute_rrsi_acceptance_gate(
        incumbent_trajs=inc,
        candidate_trajs=cand_novel,
        s_star=0.5,
        candidate_components=["skill"],
        accepted_component_counts={"skill": 0},
        config=cfg,
    )
    self.assertTrue(res_novel.passed)
    self.assertEqual(res_novel.structural_novelty_nu, 1)

    # 5. Drop below S* - delta -> REJECT by stability floor (Eq. 5)
    cand_drop = [
        _make_traj(f"t_{i}", "H5", s, 0.4, tokens=1500)
        for i in range(10)
        for s in (0, 1)
    ]
    res_drop = compute_rrsi_acceptance_gate(
        incumbent_trajs=inc,
        candidate_trajs=cand_drop,
        s_star=0.5,
        candidate_components=["skill"],
        accepted_component_counts={"skill": 0},
        config=cfg,
    )
    self.assertFalse(res_drop.passed)
    self.assertEqual(res_drop.admissibility_branch, "rejected_stability_floor")

  def test_infra_errors_excluded_from_both_arms_not_scored_as_zero(self) -> None:
    """Verifies infra_error pairs are excluded from both arms and >20% aborts."""
    cfg = RRSIRegularizationConfig(noise_band_delta=0.017, max_infra_error_rate=0.20)
    inc = [_make_traj(f"t_{i}", "H0", 0, 1.0, tokens=2000) for i in range(10)]
    cand = [_make_traj("t_0", "H1", 0, 0.0, tokens=0, infra_error=True)] + [
        _make_traj(f"t_{i}", "H1", 0, 1.0, tokens=1800) for i in range(1, 10)
    ]
    res = compute_rrsi_acceptance_gate(
        incumbent_trajs=inc,
        candidate_trajs=cand,
        s_star=1.0,
        candidate_components=["control_flow"],
        accepted_component_counts={"control_flow": 1},
        config=cfg,
    )
    self.assertEqual(res.num_excluded_infra_pairs, 1)
    self.assertEqual(res.num_valid_pairs, 9)
    self.assertAlmostEqual(res.candidate_score, 1.0, places=4)
    self.assertTrue(res.passed)

    cand_many_err = [
        _make_traj(f"t_{i}", "H2", 0, 0.0, infra_error=(i < 4))
        for i in range(10)
    ]
    res_abort = compute_rrsi_acceptance_gate(
        incumbent_trajs=inc,
        candidate_trajs=cand_many_err,
        s_star=1.0,
        candidate_components=["control_flow"],
        accepted_component_counts={"control_flow": 1},
        config=cfg,
    )
    self.assertFalse(res_abort.passed)
    self.assertTrue(res_abort.infra_abort)
    self.assertEqual(res_abort.admissibility_branch, "rejected_infra_error")

  def test_gate_statistical_power_for_realistic_improvements(self) -> None:
    """Verifies high acceptance power for true +8pp gains on M=15 tasks."""
    rng = random.Random(20261023)
    cfg = RRSIRegularizationConfig(noise_band_delta=0.017)
    num_tasks = 15
    k_seeds = 2
    n_simulations = 200
    accepted_count = 0

    base_probs = [0.25 + 0.02 * i for i in range(num_tasks)]
    true_gain = 0.08

    for _ in range(n_simulations):
      inc_trajs = []
      cand_trajs = []
      for i, p in enumerate(base_probs):
        for s in range(k_seeds):
          u = rng.random()
          inc_pass = 1.0 if u < p else 0.0
          cand_pass = 1.0 if u < min(0.98, p + true_gain) else 0.0
          inc_trajs.append(_make_traj(f"task_{i}", "H0", s, inc_pass, tokens=2000))
          cand_trajs.append(_make_traj(f"task_{i}", "H1", s, cand_pass, tokens=2100))

      res = compute_rrsi_acceptance_gate(
          incumbent_trajs=inc_trajs,
          candidate_trajs=cand_trajs,
          s_star=sum(t.reward for t in inc_trajs) / len(inc_trajs),
          candidate_components=["control_flow"],
          accepted_component_counts={"control_flow": 1},
          config=cfg,
      )
      if res.passed:
        accepted_count += 1

    power = accepted_count / n_simulations
    self.assertGreaterEqual(
        power,
        0.75,
        f"Expected gate statistical power >= 0.75 for +8pp gain on 15 tasks, got {power:.2%}",
    )

  def test_noise_band_calibration_and_bootstrap_ci(self) -> None:
    """Verifies half-split H0 noise calibration and 10,000-resample bootstrap CI."""
    trajs = []
    for i in range(10):
      for s in range(4):
        reward = 1.0 if (i + s) % 2 == 0 else 0.0
        trajs.append(_make_traj(f"t_{i}", "H0", s, reward))
    cal = calibrate_noise_band_delta(trajs)
    self.assertGreaterEqual(cal["calibrated_delta"], 0.017)
    self.assertEqual(cal["num_tasks"], 10)

    ci_low, ci_high = compute_paired_bootstrap_ci([0.1, 0.2, 0.15, 0.05, 0.1])
    self.assertGreater(ci_low, 0.0)
    self.assertGreaterEqual(ci_high, ci_low)

  def test_checkpoint_save_and_resume_restores_full_state(self) -> None:
    """Verifies checkpoints store and restore champion, archive, edit_history, and s_star."""
    with tempfile.TemporaryDirectory() as tmpdir:
      work_dir = Path(tmpdir)
      router = GeminiTieredRouter(
          config=GeminiModelConfig(api_key=None),
          simulated_responder=SimulatedTieredGeminiResponder(),
      )
      runner = Terminus2LocalRunner(
          router=router,
          use_docker=False,
          allow_host_fallback=True,
          allowed_runs_root=work_dir / "runs",
      )
      opt = RRSIHarnessOptimizer(router=router, runner=runner, work_dir=work_dir)
      h0 = Terminus2HarnessConfig(version="H0")
      h1 = h0.clone("H1")
      h1.mutation_summary = "Test checkpointed champion"
      opt.archive = [h0, h1]
      opt.s_star = 0.85
      opt.score_history = [0.5, 0.85]
      ckpt_path = opt.save_checkpoint(round_idx=3, champion=h1)

      opt2 = RRSIHarnessOptimizer(router=router, runner=runner, work_dir=work_dir)
      round_done, restored_champ = opt2.load_checkpoint(ckpt_path)
      self.assertEqual(round_done, 3)
      self.assertEqual(restored_champ.version, "H1")
      self.assertEqual(restored_champ.mutation_summary, "Test checkpointed champion")
      self.assertAlmostEqual(opt2.s_star, 0.85)
      self.assertEqual(len(opt2.archive), 2)


if __name__ == "__main__":
  unittest.main()
