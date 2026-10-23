"""Unit Tests for Terminus-2 Harness, Security Guards, Wait Timing & TB2 Loader (`test_harness.py`)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest

from rrsi_exp.benchmark_tasks import build_benchmark_splits
from rrsi_exp.denigma_zip_exporter import (
    export_denigma_task_zip,
    validate_denigma_zip,
)
from rrsi_exp.rrsi_optimizer import (
    detect_changed_loci,
    deterministic_leakage_scan,
)
from rrsi_exp.tasks.tb2_loader import (
    load_tb2_tasks_from_dir,
    materialize_task_to_tb2_dir,
)
from rrsi_exp.terminus2_local_harness import (
    BASELINE_TERMINUS2_PROMPT_TEMPLATE,
    LocalTmuxSession,
    SkillDocument,
    Terminus2HarnessConfig,
    validate_interceptor_ast,
    validate_prompt_placeholders,
    validate_workspace_inside_runs_dir,
)


class Terminus2HarnessTests(unittest.TestCase):
  """Tests prompt integrity, AST/subprocess sandboxing, workspace guard, wait timing, and TB2 loader."""

  def test_baseline_prompt_has_no_double_braces(self) -> None:
    self.assertNotIn("{{", BASELINE_TERMINUS2_PROMPT_TEMPLATE)
    self.assertNotIn("}}", BASELINE_TERMINUS2_PROMPT_TEMPLATE)
    h0 = Terminus2HarnessConfig()
    rendered = h0.render_prompt("Fix bug", "root@container:/workspace#")
    self.assertIn('"analysis":', rendered)
    self.assertNotIn("{{", rendered)

  def test_placeholder_and_ast_integrity_validation(self) -> None:
    ok, _ = validate_prompt_placeholders(
        "Task: {instruction}\nState: {terminal_state}", "Hist: {history}"
    )
    self.assertTrue(ok)
    ok_bad, _ = validate_prompt_placeholders("Task only: {instruction}", "Hist: {history}")
    self.assertFalse(ok_bad)

    ok_ast, _ = validate_interceptor_ast(
        "import os\ndef intercept_observation(terminal_output: str, turn_idx: int) -> str:\n    return terminal_output\n"
    )
    self.assertFalse(ok_ast)

  def test_interceptor_subprocess_isolation_and_timeout(self) -> None:
    h = Terminus2HarnessConfig()
    h.observation_interceptor_code = (
        "def intercept_observation(terminal_output: str, turn_idx: int) -> str:\n"
        "    while True:\n"
        "        pass\n"
        "    return 'never'\n"
    )
    t0 = time.monotonic()
    out = h.run_interceptor("raw_pane_text", turn_idx=1, timeout_sec=0.4)
    elapsed = time.monotonic() - t0
    self.assertEqual(out, "raw_pane_text")
    self.assertLess(elapsed, 2.0)

  def test_workspace_path_guard_blocks_repo_root_and_outside_dirs(self) -> None:
    """[Structure #1] Verifies runner refuses any workspace outside `runs/`."""
    with tempfile.TemporaryDirectory() as tmpdir:
      root = Path(tmpdir)
      runs_dir = root / "runs"
      runs_dir.mkdir()
      valid_ws = runs_dir / "trial_01"
      checked = validate_workspace_inside_runs_dir(valid_ws, runs_dir)
      self.assertEqual(checked, valid_ws.resolve())

      with self.assertRaises(ValueError):
        validate_workspace_inside_runs_dir(root, runs_dir)
      with self.assertRaises(ValueError):
        validate_workspace_inside_runs_dir(runs_dir, runs_dir)

  def test_command_wait_supports_durations_beyond_two_seconds(self) -> None:
    """[P0 #2] Verifies send_keystrokes waits beyond 2.0s for a 2.4s foreground command."""
    with tempfile.TemporaryDirectory() as tmpdir:
      ws = Path(tmpdir) / "runs" / "wait_test"
      sess = LocalTmuxSession("test_wait_gt_2s", ws)
      try:
        sess.start()
        t0 = time.monotonic()
        sess.send_keystrokes(
            "python3 -c 'import time; time.sleep(2.1); print(\"DONE_SLEEP_21\")'\n",
            duration=2.4,
        )
        elapsed = time.monotonic() - t0
        pane = sess.capture_pane()
        self.assertGreaterEqual(elapsed, 2.3)
        self.assertIn("DONE_SLEEP_21", pane)
      finally:
        sess.close()

  def test_tb2_loader_and_denigma_exporter_leave_no_staging_dirs(self) -> None:
    """[P0 #4 & Structure #2] Verifies TB2 directory materialization/loading and clean zip export."""
    train, sel, test = build_benchmark_splits()
    all_tasks = train + sel + test
    with tempfile.TemporaryDirectory() as tmpdir:
      tb2_root = Path(tmpdir) / "tb2_tasks"
      for task in all_tasks:
        materialize_task_to_tb2_dir(task, tb2_root)
      loaded = load_tb2_tasks_from_dir(tb2_root)
      self.assertEqual(len(loaded), 5)

      exports_dir = Path(tmpdir) / "exports"
      h1 = Terminus2HarnessConfig(
          version="H1",
          skills=[
              SkillDocument(
                  name="cli-check",
                  description="Verify outputs",
                  body_markdown="# Check\nRun verification.",
              )
          ],
      )
      zip_path = exports_dir / "bundle.zip"
      export_denigma_task_zip(h1, loaded[0], zip_path)
      ok, names = validate_denigma_zip(zip_path)
      self.assertTrue(ok)
      self.assertIn("environment/workspace_seed/.skills/cli-check/SKILL.md", names)
      # Verify no _staging_* directories were left in exports_dir
      leftover_dirs = [p.name for p in exports_dir.iterdir() if p.is_dir()]
      self.assertEqual(leftover_dirs, [])

  def test_deterministic_leakage_scanner_and_locus_detector(self) -> None:
    train, sel, test = build_benchmark_splits()
    all_tasks = train + sel + test
    h0 = Terminus2HarnessConfig(version="H0")
    h1 = h0.clone("H1")
    h1.summarization_prompt += "\nCheck summary.json"
    self.assertEqual(detect_changed_loci(h0, h1), ["summarization_prompt"])
    matched = deterministic_leakage_scan(h1, all_tasks)
    self.assertIn("summary.json", matched)


if __name__ == "__main__":
  unittest.main()
