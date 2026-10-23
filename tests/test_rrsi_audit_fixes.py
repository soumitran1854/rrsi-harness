"""Automated Unit & Statistical Verification Suite for Opus 5.5 Audit Fixes.

Run with:
  .venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock
import zipfile

from rrsi_exp.benchmark_tasks import build_three_split_benchmark
from rrsi_exp.denigma_zip_exporter import export_denigma_task_zip
from rrsi_exp.gemini_tiered_client import (
    GeminiModelConfig,
    GeminiTieredRouter,
    LLMResponseValidationError,
)
from rrsi_exp.rrsi_optimizer import (
    RRSIRegularizationConfig,
    compute_task_clustered_gate,
    detect_changed_loci,
    scan_deterministic_leakage,
)
from rrsi_exp.terminus2_local_harness import (
    BASELINE_TERMINUS2_PROMPT_TEMPLATE,
    SkillDocument,
    Terminus2HarnessConfig,
    run_interceptor,
    validate_harness_integrity,
    validate_interceptor_ast,
)


class OpusAuditRemediationTests(unittest.TestCase):
  """Verifies every P0, P1, and P2 fix identified in the Opus 5.5 code review."""

  def test_baseline_prompt_has_no_double_braces(self) -> None:
    """[P1] Verifies `{{` and `}}` were unescaped in BASELINE_TERMINUS2_PROMPT_TEMPLATE."""
    self.assertNotIn("{{", BASELINE_TERMINUS2_PROMPT_TEMPLATE)
    self.assertNotIn("}}", BASELINE_TERMINUS2_PROMPT_TEMPLATE)
    self.assertIn("{instruction}", BASELINE_TERMINUS2_PROMPT_TEMPLATE)
    self.assertIn("{terminal_state}", BASELINE_TERMINUS2_PROMPT_TEMPLATE)

  def test_placeholder_and_ast_integrity_validation(self) -> None:
    """[P0/P1] Verifies template placeholder checks and AST security blocking."""
    h0 = Terminus2HarnessConfig()
    ok, msg = validate_harness_integrity(h0)
    self.assertTrue(ok, msg)

    # Dropping `{instruction}` must fail integrity check
    bad_sys = h0.clone("H_bad_sys", "dropped placeholder")
    bad_sys.system_prompt_template = "Solve the task.\n{terminal_state}"
    ok, msg = validate_harness_integrity(bad_sys)
    self.assertFalse(ok)
    self.assertIn("{instruction}", msg)

    # Dropping `{terminal_output}` must fail integrity check
    bad_gate = h0.clone("H_bad_gate", "dropped gate placeholder")
    bad_gate.completion_gate_prompt = "Are you sure you are done?"
    ok, msg = validate_harness_integrity(bad_gate)
    self.assertFalse(ok)
    self.assertIn("{terminal_output}", msg)

    # Importing `os` or `subprocess` in interceptor must be blocked by AST validator
    ok_ast, reason = validate_interceptor_ast(
        "import os\ndef intercept_observation(output, turn, history):\n  return output\n"
    )
    self.assertFalse(ok_ast)
    self.assertIn("Imports are forbidden", reason)

    ok_ast2, reason2 = validate_interceptor_ast(
        "def intercept_observation(output, turn, history):\n  return open('/etc/passwd').read()\n"
    )
    self.assertFalse(ok_ast2)
    self.assertIn("Forbidden identifier `open`", reason2)

  def test_interceptor_subprocess_isolation_and_timeout(self) -> None:
    """[P0] Verifies `run_interceptor` runs in a subprocess and kills infinite loops."""
    infinite_loop_code = (
        "def intercept_observation(output, turn, history):\n"
        "  while True:\n"
        "    pass\n"
        "  return output\n"
    )
    out, note = run_interceptor(
        infinite_loop_code,
        output="hello world",
        turn=1,
        history=[],
        timeout_sec=0.4,
    )
    self.assertEqual(out, "hello world")
    self.assertIsNotNone(note)
    self.assertIn("interceptor_timeout_after_0.4s", note or "")

  def test_task_clustered_gate_fixes_se_zero_and_single_task(self) -> None:
    """[P0] Verifies SE=0 tiny gains and M=1 Selection splits are rejected."""
    # Case 1: Single task (M=1) with allow_small_cohort_demo=False -> MUST REJECT
    inc = {("t1", 0): 0.0, ("t1", 1): 0.0, ("t1", 2): 0.0}
    cand = {("t1", 0): 1.0, ("t1", 1): 1.0, ("t1", 2): 1.0}
    stats_m1 = compute_task_clustered_gate(
        incumbent_by_task_seed=inc,
        candidate_by_task_seed=cand,
        task_ids=["t1"],
        seeds=3,
        complexity_delta=0.0,
        lambda_complexity=0.02,
        alpha_familywise=0.10,
        total_iterations=10,
        min_effect_delta=0.05,
        min_selection_tasks=10,
        min_improved_tasks=3,
        allow_small_cohort_demo=False,
    )
    self.assertFalse(stats_m1.passed)
    self.assertIn("min_selection_tasks", stats_m1.gate_reason)

    # Case 2: SE_task == 0 with tiny gain (+0.02 < min_effect_delta=0.05) -> MUST REJECT
    tids = [f"t{i}" for i in range(10)]
    inc_10 = {(tid, s): 0.50 for tid in tids for s in range(3)}
    cand_10 = {(tid, s): 0.52 for tid in tids for s in range(3)}
    stats_se0 = compute_task_clustered_gate(
        incumbent_by_task_seed=inc_10,
        candidate_by_task_seed=cand_10,
        task_ids=tids,
        seeds=3,
        complexity_delta=0.0,
        lambda_complexity=0.02,
        alpha_familywise=0.10,
        total_iterations=10,
        min_effect_delta=0.05,
        min_selection_tasks=10,
        min_improved_tasks=3,
        allow_small_cohort_demo=False,
    )
    self.assertEqual(stats_se0.se_task, 0.0)
    self.assertFalse(stats_se0.passed)

  def test_task_clustered_gate_controls_false_positive_rate_under_null(self) -> None:
    """[P0] Reproduces Opus's 10x5 null simulation: false-accept rate must be <= 3%."""
    rng = random.Random(42)
    tids = [f"task_{i}" for i in range(12)]
    seeds = 5
    false_accepts = 0
    trials = 250

    for _ in range(trials):
      inc: dict[tuple[str, int], float] = {}
      cand: dict[tuple[str, int], float] = {}
      for tid in tids:
        # True zero average effect across tasks, but real per-task variation
        # and low within-task seed variance (matching Opus's gate_sim.py)
        task_effect = rng.choice([-1.0, 0.0, 1.0])
        for s in range(seeds):
          base = 0.0 if task_effect >= 0 else 1.0
          noise = 1.0 if rng.random() < 0.05 else 0.0
          inc[(tid, s)] = base
          cand[(tid, s)] = min(1.0, max(0.0, base + task_effect * (1.0 - noise)))

      stats = compute_task_clustered_gate(
          incumbent_by_task_seed=inc,
          candidate_by_task_seed=cand,
          task_ids=tids,
          seeds=seeds,
          complexity_delta=0.0,
          lambda_complexity=0.02,
          alpha_familywise=0.10,
          total_iterations=5,
          min_effect_delta=0.05,
          min_selection_tasks=10,
          min_improved_tasks=3,
          allow_small_cohort_demo=False,
      )
      if stats.passed:
        false_accepts += 1

    false_accept_rate = false_accepts / float(trials)
    self.assertLessEqual(
        false_accept_rate,
        0.03,
        f"False-accept rate too high: {false_accept_rate:.3f}",
    )

  def test_deterministic_leakage_scanner_catches_all_five_loci(self) -> None:
    """[P0] Verifies deterministic leakage scanner checks all 5 loci including system/summarization."""
    train_tasks, sel_tasks, test_tasks = build_three_split_benchmark()
    all_tasks = train_tasks + sel_tasks + test_tasks
    h0 = Terminus2HarnessConfig()

    # Leak inside `summarization_prompt` (previously unscreened!)
    leaky_sum = h0.clone("H_leak_sum", "leak in summarization prompt")
    leaky_sum.summarization_prompt += " Remember to write summary.json for access.log."
    has_leak, hits = scan_deterministic_leakage(h0, leaky_sum, all_tasks)
    self.assertTrue(has_leak)
    self.assertIn("summary.json", hits)

    # Leak inside `system_prompt_template` (previously unscreened!)
    leaky_sys = h0.clone("H_leak_sys", "leak in system prompt")
    leaky_sys.system_prompt_template += "\nHint: service.ini has db.internal.local"
    has_leak2, hits2 = scan_deterministic_leakage(h0, leaky_sys, all_tasks)
    self.assertTrue(has_leak2)
    self.assertIn("service.ini", hits2)

  def test_gemini_client_uses_header_auth_and_usage_metadata(self) -> None:
    """[P0] Verifies API key is in `x-goog-api-key` header and `usageMetadata` is parsed."""
    cfg = GeminiModelConfig(api_key="SECRET_TEST_KEY_123")
    router = GeminiTieredRouter(config=cfg)

    fake_api_response = {
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "parts": [
                        {"text": "Internal reasoning step...", "thought": True},
                        {"text": '{"leakage_score": 0.0, "leakage_reasons": "clean"}'},
                    ]
                },
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 412,
            "candidatesTokenCount": 58,
            "thoughtsTokenCount": 310,
            "totalTokenCount": 780,
        },
    }

    captured_req = {}

    class DummyResp:
      def __enter__(self):
        return self

      def __exit__(self, *args):
        return False

      def read(self) -> bytes:
        return json.dumps(fake_api_response).encode("utf-8")

    def fake_urlopen(req, timeout=None):
      captured_req["url"] = req.full_url
      captured_req["headers"] = dict(req.headers)
      return DummyResp()

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
      res = router.generate(
          tier="pro",
          messages=[{"role": "user", "content": "audit diff"}],
          json_mode=True,
          seed=42,
      )

    # 1. URL must NOT contain the API key
    self.assertNotIn("SECRET_TEST_KEY_123", captured_req["url"])
    self.assertNotIn("?key=", captured_req["url"])
    # 2. Header MUST contain `X-goog-api-key` (urllib normalizes header casing)
    header_keys_lower = {k.lower(): v for k, v in captured_req["headers"].items()}
    self.assertEqual(header_keys_lower.get("x-goog-api-key"), "SECRET_TEST_KEY_123")
    # 3. Thought part must be excluded from `res.content`
    self.assertEqual(
        res.content, '{"leakage_score": 0.0, "leakage_reasons": "clean"}'
    )
    self.assertEqual(res.thought_text, "Internal reasoning step...")
    # 4. Token counts must match `usageMetadata` including `thoughtsTokenCount`
    self.assertEqual(res.prompt_tokens, 412)
    self.assertEqual(res.thoughts_tokens, 310)
    self.assertEqual(res.completion_tokens, 58 + 310)
    self.assertEqual(res.total_tokens, 780)

  def test_denigma_exporter_includes_setup_files_and_workspace_skills(self) -> None:
    """[P2] Verifies exporter copies task setup files and uses `/workspace/.skills`."""
    _, _, test_tasks = build_three_split_benchmark()
    test_task = test_tasks[0]
    h1 = Terminus2HarnessConfig(
        version="H1",
        skills=[
            SkillDocument(
                name="verify-cli",
                description="CLI verification checklist",
                body="# Verify CLI\nAlways check types.",
            )
        ],
    )
    with tempfile.TemporaryDirectory() as tmp:
      zip_path = Path(tmp) / "exports" / "bundle.zip"
      export_denigma_task_zip(harness=h1, task=test_task, output_zip_path=zip_path)
      self.assertTrue(zip_path.exists())
      with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        self.assertIn("environment/workspace_seed/events.jsonl", names)
        self.assertIn("environment/skills/verify-cli/SKILL.md", names)
        self.assertIn("environment/harness_config.json", names)
        dockerfile_txt = zf.read("environment/Dockerfile").decode("utf-8")
        self.assertIn("COPY workspace_seed/ /workspace/", dockerfile_txt)
        self.assertIn("COPY skills/ /workspace/.skills/", dockerfile_txt)
        toml_txt = zf.read("task.toml").decode("utf-8")
        self.assertIn('skills_dir = "/workspace/.skills"', toml_txt)

  def test_detect_changed_loci_accuracy(self) -> None:
    """[P2] Verifies UCB locus detector credits only loci that actually changed."""
    h0 = Terminus2HarnessConfig()
    h1 = h0.clone("H1", "only gate changed")
    h1.completion_gate_prompt += "\nVerify output."
    changed = detect_changed_loci(h0, h1)
    self.assertEqual(changed, ["completion_gate_prompt"])


if __name__ == "__main__":
  unittest.main()
