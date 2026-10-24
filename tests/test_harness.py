"""Unit Tests for Terminus-2 Harness, Security Guards, Special Keys & TB2 Loader (`test_harness.py`)."""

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
    BASELINE_COMPLETION_GATE_PROMPT,
    BASELINE_TERMINUS2_PROMPT_TEMPLATE,
    FORBIDDEN_AST_MODULES,
    LocalTmuxSession,
    SkillDocument,
    Terminus2HarnessConfig,
    validate_interceptor_ast,
    validate_prompt_placeholders,
    validate_workspace_inside_runs_dir,
)


class Terminus2HarnessTests(unittest.TestCase):
  """Tests prompt integrity, AST/subprocess sandboxing, C-c keystrokes, wait timing, and Harbor tasks."""

  def test_baseline_prompt_matches_terminus2_and_has_no_double_braces(self) -> None:
    """[P1 #3] Verifies exact Terminus-2 prompt structure, C-c/C-d docs, and max_turns=30."""
    self.assertNotIn("{{", BASELINE_TERMINUS2_PROMPT_TEMPLATE)
    self.assertNotIn("}}", BASELINE_TERMINUS2_PROMPT_TEMPLATE)
    self.assertIn("C-c for Ctrl+C (interrupt)", BASELINE_TERMINUS2_PROMPT_TEMPLATE)
    self.assertIn("C-d for Ctrl+D (EOF)", BASELINE_TERMINUS2_PROMPT_TEMPLATE)
    self.assertIn("{skills_section}", BASELINE_TERMINUS2_PROMPT_TEMPLATE)
    self.assertIn("{terminal_output}", BASELINE_COMPLETION_GATE_PROMPT)

    h0 = Terminus2HarnessConfig()
    self.assertEqual(h0.max_turns, 30)
    self.assertEqual(h0.summarization_turn_threshold, 20)
    rendered = h0.render_prompt("Fix bug", "root@container:/app#")
    self.assertIn('"analysis":', rendered)
    self.assertNotIn("{{", rendered)

  def test_placeholder_and_ast_integrity_validation(self) -> None:
    """[P0 #6 & P1 #4] Verifies all 5 required placeholders and 'inspect' AST block."""
    self.assertIn("inspect", FORBIDDEN_AST_MODULES)
    self.assertNotIn(" inspect", FORBIDDEN_AST_MODULES)

    ok, _ = validate_prompt_placeholders(
        "Skills: {skills_section}\nTask: {instruction}\nState: {terminal_state}",
        "Screen: {terminal_output}",
        "Hist: {history}",
    )
    self.assertTrue(ok)

    # Missing {skills_section} in system_prompt_template -> must fail
    ok_no_skills, msg_skills = validate_prompt_placeholders(
        "Task: {instruction}\nState: {terminal_state}",
        "Screen: {terminal_output}",
        "Hist: {history}",
    )
    self.assertFalse(ok_no_skills)
    self.assertIn("{skills_section}", msg_skills)

    # Missing {terminal_output} in completion_gate_prompt -> must fail
    ok_no_gate, msg_gate = validate_prompt_placeholders(
        "Skills: {skills_section}\nTask: {instruction}\nState: {terminal_state}",
        "Are you sure you are done?",
        "Hist: {history}",
    )
    self.assertFalse(ok_no_gate)
    self.assertIn("{terminal_output}", msg_gate)

    # Missing {history} in summarization_prompt -> must fail
    ok_no_hist, _ = validate_prompt_placeholders(
        "Skills: {skills_section}\nTask: {instruction}\nState: {terminal_state}",
        "Screen: {terminal_output}",
        "Summarize without placeholder",
    )
    self.assertFalse(ok_no_hist)

    ok_ast, _ = validate_interceptor_ast(
        "import inspect\ndef intercept_observation(terminal_output: str, turn_idx: int) -> str:\n    return terminal_output\n"
    )
    self.assertFalse(ok_ast)

  def test_tmux_ctrl_c_interrupts_hung_foreground_command(self) -> None:
    """[P0 #2] Verifies sending 'C-c' sends SIGINT instead of literal characters 'C-c'."""
    with tempfile.TemporaryDirectory() as tmpdir:
      ws = Path(tmpdir) / "runs" / "ctrl_c_test"
      sess = LocalTmuxSession("test_ctrl_c_sigint", ws)
      try:
        sess.start()
        # Start a 30-second foreground sleep with a brief 0.2s wait so it stays running
        sess.send_keystrokes("sleep 30\n", duration=0.2)
        # Now send "C-c" to interrupt the hung foreground sleep
        t0 = time.monotonic()
        sess.send_keystrokes("C-c", duration=0.2)
        # Immediately run an echo command; if C-c worked, the shell is free and executes it!
        sess.send_keystrokes("echo CTRL_C_RECOVERED_OK\n", duration=0.2)
        elapsed = time.monotonic() - t0
        pane = sess.capture_pane()
        self.assertLess(elapsed, 3.0)
        self.assertIn("CTRL_C_RECOVERED_OK", pane)
      finally:
        sess.close()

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
    """Verifies runner refuses any workspace outside `runs/`."""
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
    """Verifies send_keystrokes waits beyond 2.0s for a 2.4s foreground command."""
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

  def test_real_harbor_tasks_load_workdir_and_skills_correctly(self) -> None:
    """[P0 #7] Verifies real Harbor tasks (`hello-world`, `hello-workdir`, `hello-skills`) parse workdir & skills."""
    harbor_dir = Path(__file__).resolve().parents[1] / "tasks" / "harbor_real"
    loaded = load_tb2_tasks_from_dir(harbor_dir)
    by_id = {t.task_id: t for t in loaded}
    self.assertIn("hello-world", by_id)
    self.assertIn("hello-workdir", by_id)
    self.assertIn("hello-skills", by_id)

    # hello-world uses WORKDIR /app from Dockerfile
    self.assertEqual(by_id["hello-world"].workdir, "/app")
    self.assertIn("test_state.py", by_id["hello-world"].verifier_extra_files)

    # hello-workdir uses workdir = "/custom-workdir" from task.toml
    self.assertEqual(by_id["hello-workdir"].workdir, "/custom-workdir")

    # hello-skills uses WORKDIR /app, skills_dir = "/skills", and loads generate-greeting/SKILL.md
    self.assertEqual(by_id["hello-skills"].workdir, "/app")
    self.assertEqual(by_id["hello-skills"].skills_dir, "/skills")
    self.assertEqual(len(by_id["hello-skills"].task_skills), 1)
    self.assertEqual(by_id["hello-skills"].task_skills[0].name, "generate-greeting")
    self.assertIn("Hello from Harbor Skills!", by_id["hello-skills"].task_skills[0].body_markdown)

  def test_tb2_loader_and_denigma_exporter_leave_no_staging_dirs(self) -> None:
    """Verifies TB2 directory materialization/loading and clean zip export."""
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
