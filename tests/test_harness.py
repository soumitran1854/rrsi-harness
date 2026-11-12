"""Unit tests for `harnesses/terminus2_base/`, `task_loader.py`, `sandbox.py`, and Plug-and-Play `AgentHarness` Contract."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from rrsi_exp.contracts import (
    ExecResult,
    HarnessEditableState,
    load_harness_plugin,
)
from rrsi_exp.llm_client import GeminiModelConfig, GeminiTieredRouter
from rrsi_exp.rrsi_optimizer import (
    RRSIHarnessOptimizer,
    RRSIRegularizationConfig,
)
from rrsi_exp.sandbox import (
    HostSubprocessSandbox,
    TrialExecutor,
    validate_workspace_inside_runs_dir,
)
from rrsi_exp.task_loader import load_task, load_tasks_from_dir


REPO_ROOT = Path(__file__).resolve().parents[1]
TERMINUS2_DIR = REPO_ROOT / "harnesses" / "terminus2_base"


class TestTerminus2HarnessAndContract(unittest.TestCase):

  def setUp(self) -> None:
    self.harness = load_harness_plugin(TERMINUS2_DIR)

  def test_terminus2_plugin_contract_and_5_loci(self) -> None:
    self.assertEqual(self.harness.name, "terminus-2")
    specs = list(self.harness.editable_components())
    self.assertEqual(len(specs), 5)
    self.assertEqual(
        self.harness.locus_to_rrsi_component(),
        {
            "system_prompt": "prompt",
            "completion_gate": "control_flow",
            "output_interceptor": "output_plumbing",
            "summarizer_prompts": "context_mgmt",
            "skills": "skill",
        },
    )
    ok, msg = self.harness.validate_editable_state(self.harness.default_editable_dir)
    self.assertTrue(ok, msg)

  def test_editable_state_validator_rejects_missing_placeholders_and_unsafe_ast(
      self,
  ) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      cand = Path(tmp) / "editable"

      # 1. Missing {instruction} in system_prompt.txt
      self.harness.clone_editable_dir(self.harness.default_editable_dir, cand)
      (cand / "1_prompt" / "system_prompt.txt").write_text(
          "Only terminal: {terminal_state}", encoding="utf-8"
      )
      ok, msg = self.harness.validate_editable_state(cand)
      self.assertFalse(ok)
      self.assertIn("{instruction}", msg)

      # 2. Missing {terminal_output} in completion_gate.txt
      self.harness.clone_editable_dir(self.harness.default_editable_dir, cand)
      (cand / "2_control_flow" / "completion_gate.txt").write_text(
          "Are you sure you are done?", encoding="utf-8"
      )
      ok, msg = self.harness.validate_editable_state(cand)
      self.assertFalse(ok)
      self.assertIn("{terminal_output}", msg)

      # 3. Forbidden `import os` in interceptor.py
      self.harness.clone_editable_dir(self.harness.default_editable_dir, cand)
      (cand / "3_output_plumbing" / "interceptor.py").write_text(
          "import os\ndef intercept_observation(terminal_output: str, turn_idx: int) -> str:\n    return terminal_output\n",
          encoding="utf-8",
      )
      ok, msg = self.harness.validate_editable_state(cand)
      self.assertFalse(ok)
      self.assertIn("Disallowed import", msg)

      # 4. Missing {summary} in summarizer_prompts.json
      self.harness.clone_editable_dir(self.harness.default_editable_dir, cand)
      sum_path = cand / "4_context_mgmt" / "summarizer_prompts.json"
      sum_data = json.loads(sum_path.read_text(encoding="utf-8"))
      sum_data["question_prompt"] = "Task: {instruction}, Screen: {current_screen}"
      sum_path.write_text(json.dumps(sum_data), encoding="utf-8")
      ok, msg = self.harness.validate_editable_state(cand)
      self.assertFalse(ok)
      self.assertIn("{summary}", msg)

  def test_apply_edits_enforces_allowed_loci_and_generates_diff(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      cand_dir = Path(tmp) / "H1_editable"
      proposal = {
          "mutation_summary": "Add completion checklist and CLI verification skill",
          "edited_loci": ["completion_gate", "skills", "system_prompt"],
          "updates": {
              "completion_gate": "State:\n{terminal_output}\nVerify outputs before true.",
              "skills": [{
                  "name": "verify-json",
                  "description": "Validate JSON output files",
                  "body_markdown": "Run `python3 -m json.tool <file>`.",
              }],
              "system_prompt": "SHOULD NOT BE APPLIED: {instruction} {terminal_state}",
          },
      }
      # Allow ONLY completion_gate and skills (b_t = 2)
      changed = self.harness.apply_edits(
          parent_editable_dir=self.harness.default_editable_dir,
          target_editable_dir=cand_dir,
          proposal=proposal,
          allowed_loci=["completion_gate", "skills"],
      )
      self.assertEqual(set(changed), {"completion_gate", "skills"})
      self.assertTrue((cand_dir / "5_skills" / "verify-json" / "SKILL.md").is_file())
      # system_prompt was NOT in allowed_loci, so it must match H0
      self.assertEqual(
          (cand_dir / "1_prompt" / "system_prompt.txt").read_text(encoding="utf-8"),
          (self.harness.default_editable_dir / "1_prompt" / "system_prompt.txt").read_text(
              encoding="utf-8"
          ),
      )

      p_state = HarnessEditableState(
          version="H0", editable_dir=self.harness.default_editable_dir
      )
      c_state = HarnessEditableState(version="H1", editable_dir=cand_dir)
      diff_txt = self.harness.diff_editable_states(p_state, c_state)
      self.assertIn("2_control_flow/completion_gate.txt", diff_txt)
      self.assertIn("5_skills/verify-json/SKILL.md", diff_txt)

      # Revert `skills` and confirm only `completion_gate` remains changed
      self.harness.revert_locus(cand_dir, self.harness.default_editable_dir, "skills")
      self.assertEqual(
          self.harness.detect_changed_loci(self.harness.default_editable_dir, cand_dir),
          ["completion_gate"],
      )

  def test_terminus_json_plain_parser_upstream_behaviors(self) -> None:
    import sys

    mod_pkg = [m for k, m in sys.modules.items() if k.endswith(".harness") and hasattr(m, "Terminus2Harness")][0]
    pkg_prefix = mod_pkg.__name__.rsplit(".", 1)[0]
    parser_mod = sys.modules[f"{pkg_prefix}.json_parser"]
    parser = parser_mod.TerminusJSONPlainParser()

    # 1. Auto-fix missing closing brace `}`
    broken = '{"analysis": "check", "plan": "run ls", "commands": [{"keystrokes": "ls\\n", "duration": 0.5}], "task_complete": false'
    res1 = parser.parse_response(broken)
    self.assertEqual(res1.error, "")
    self.assertIn("AUTO-CORRECTED", res1.warning)
    self.assertEqual(len(res1.commands), 1)

    # 2. Missing newline between batched commands + wrong field order warning
    batched = 'Here is my JSON:\n{"commands": [{"keystrokes": "cd /tmp", "duration": 0.1}, {"keystrokes": "pwd\\n", "duration": 0.1}], "plan": "p", "analysis": "a"}'
    res2 = parser.parse_response(batched)
    self.assertEqual(res2.error, "")
    self.assertIn("Extra text detected before JSON object", res2.warning)
    self.assertIn("should end with newline", res2.warning)
    self.assertIn("Fields appear in wrong order", res2.warning)

  def test_tmux_session_incremental_output_ctrl_c_and_16kb_paste_fallback(
      self,
  ) -> None:
    import sys

    mod_pkg = [m for k, m in sys.modules.items() if k.endswith(".harness") and hasattr(m, "Terminus2Harness")][0]
    pkg_prefix = mod_pkg.__name__.rsplit(".", 1)[0]
    tmux_mod = sys.modules[f"{pkg_prefix}.tmux_session"]
    inter_mod = sys.modules[f"{pkg_prefix}.interceptor_sandbox"]

    with tempfile.TemporaryDirectory() as tmp:
      sbx = HostSubprocessSandbox(Path(tmp) / "runs" / "t1" / "workspace")
      sbx.start()
      session = tmux_mod.TmuxSession(sandbox=sbx, session_name="unit_t2")
      session.start()
      try:
        init_out = session.get_incremental_output()
        self.assertIn("Current Terminal Screen:", init_out)

        session.send_keys("echo HELLO_TMUX_42\n", min_timeout_sec=0.25)
        inc_out = session.get_incremental_output()
        self.assertIn("HELLO_TMUX_42", inc_out)

        # Send a >18KB heredoc command to exercise `_paste_key` base64 `load-buffer`/`paste-buffer`!
        big_body = "A" * 18_500
        heredoc_cmd = f"cat <<'EOF' > big.txt\n{big_body}\nEOF\n"
        self.assertTrue(session._key_requires_paste(heredoc_cmd))
        session.send_keys(heredoc_cmd, min_timeout_sec=0.4)
        big_file = Path(sbx.workdir) / "big.txt"
        self.assertTrue(big_file.is_file())
        self.assertEqual(len(big_file.read_text(encoding="utf-8").strip()), 18_500)

        # Test Ctrl-C interrupt of foreground sleep
        session.send_keys("sleep 30\n", min_timeout_sec=0.2)
        session.send_keys(["C-c"], min_timeout_sec=0.2)
        session.send_keys("echo AFTER_CTRL_C\n", min_timeout_sec=0.25)
        after_out = session.get_incremental_output()
        self.assertIn("AFTER_CTRL_C", after_out)
      finally:
        session.stop()
        sbx.stop()

    # Verify isolated interceptor + 10KB head/tail limiter
    code = (
        "import re\n"
        "def intercept_observation(terminal_output: str, turn_idx: int) -> str:\n"
        "    return f'[t={turn_idx}] ' + re.sub(r'SECRET', 'REDACTED', terminal_output)\n"
    )
    filtered = inter_mod.run_isolated_interceptor(code, "token=SECRET", 3)
    self.assertEqual(filtered, "[t=3] token=REDACTED")

    huge = ("HEAD_" * 1500) + ("MID_" * 2000) + ("_TAIL" * 1500)
    limited = inter_mod.limit_output_length(huge, max_bytes=10_000)
    self.assertIn("HEAD_", limited)
    self.assertIn("_TAIL", limited)
    self.assertIn("output limited to 10000 bytes", limited)

    # Verify upstream Harbor `bash --login` inside Docker sandboxes vs `bash --norc --noprofile` on host
    class _FakeSandbox:
      def __init__(self, is_docker: bool) -> None:
        self.is_docker = is_docker
        self.workdir = "/workspace"
        self.commands: list[str] = []

      def exec(self, command: str, timeout_sec: float = 10.0) -> ExecResult:
        del timeout_sec
        self.commands.append(command)
        return ExecResult(return_code=0, stdout="", stderr="")

    docker_sbx = _FakeSandbox(is_docker=True)
    tmux_mod.TmuxSession(sandbox=docker_sbx, session_name="dock_t2").start()
    self.assertTrue(any("bash --login" in c for c in docker_sbx.commands))
    self.assertFalse(any("--norc" in c for c in docker_sbx.commands))

    host_sbx = _FakeSandbox(is_docker=False)
    tmux_mod.TmuxSession(sandbox=host_sbx, session_name="host_t2").start()
    self.assertTrue(any("bash --norc --noprofile" in c for c in host_sbx.commands))

  def test_canonical_task_loader_and_runs_path_guard(self) -> None:
    # `local_bench_rsi/` ignores `template_task/` during directory scan, but `load_task` loads it directly
    lb_root = REPO_ROOT / "local_bench_rsi"
    self.assertEqual(load_tasks_from_dir(lb_root), [])
    tpl = load_task(lb_root / "template_task")
    self.assertEqual(tpl.task_id, "example_task_id")

    train_tasks = load_tasks_from_dir(REPO_ROOT / "tasks" / "sample_suite" / "train")
    test_tasks = load_tasks_from_dir(REPO_ROOT / "tasks" / "sample_suite" / "test")
    self.assertEqual(len(train_tasks), 3)
    self.assertEqual(len(test_tasks), 2)

    with tempfile.TemporaryDirectory() as tmp:
      bad_path = Path(tmp) / "not_in_runs"
      with self.assertRaises(ValueError):
        validate_workspace_inside_runs_dir(bad_path)
      good_path = Path(tmp) / "runs" / "trial_01"
      self.assertEqual(
          validate_workspace_inside_runs_dir(good_path), good_path.resolve()
      )

  def test_plug_and_play_second_custom_harness_contract(self) -> None:
    """Proves `src/rrsi_exp/` evolves ANY future harness implementing `AgentHarness`."""
    with tempfile.TemporaryDirectory() as tmp:
      tmp_root = Path(tmp)
      custom_pkg = tmp_root / "dummy_shell_harness"
      (custom_pkg / "editable").mkdir(parents=True)
      (custom_pkg / "editable" / "policy.txt").write_text(
          "Solve: {instruction}\nMode: DRAFT\n", encoding="utf-8"
      )
      (custom_pkg / "harness.py").write_text(
          '''from pathlib import Path
from typing import Any, Sequence
from rrsi_exp.contracts import (
    AgentHarness, ChatMessage, EditableComponentSpec,
    LLMProvider, RolloutArtifact, RolloutStep, SandboxEnvironment,
)

class DummyShellHarness(AgentHarness):
  def __init__(self, pkg_dir: Path):
    self._pkg_dir = pkg_dir

  @property
  def name(self) -> str:
    return "dummy-shell-v1"

  @property
  def package_dir(self) -> Path:
    return self._pkg_dir

  def editable_components(self) -> Sequence[EditableComponentSpec]:
    return (EditableComponentSpec(
        locus_id="policy_prompt",
        rel_path="policy.txt",
        rrsi_component="prompt",
        description="Single policy prompt with {instruction}",
        json_schema_hint="string containing {instruction}",
    ),)

  def validate_editable_state(self, editable_dir: Path) -> tuple[bool, str]:
    txt = (editable_dir / "policy.txt").read_text(encoding="utf-8")
    return ("{instruction}" in txt, "OK" if "{instruction}" in txt else "Missing {instruction}")

  def serialize_editable_state(self, editable_dir: Path) -> dict[str, Any]:
    return {"policy_prompt": (editable_dir / "policy.txt").read_text(encoding="utf-8")}

  def apply_edits(self, parent_editable_dir: Path, target_editable_dir: Path,
                  proposal: dict[str, Any], allowed_loci: Sequence[str], max_skills_cap: int = 5) -> list[str]:
    self.clone_editable_dir(parent_editable_dir, target_editable_dir)
    updates = proposal.get("updates", {})
    if "policy_prompt" in allowed_loci and "policy_prompt" in updates:
      (target_editable_dir / "policy.txt").write_text(updates["policy_prompt"], encoding="utf-8")
    return self.detect_changed_loci(parent_editable_dir, target_editable_dir)

  def revert_locus(self, candidate_editable_dir: Path, parent_editable_dir: Path, locus_id: str) -> None:
    if locus_id == "policy_prompt":
      (candidate_editable_dir / "policy.txt").write_text(
          (parent_editable_dir / "policy.txt").read_text(encoding="utf-8"), encoding="utf-8"
      )

  def solve(self, instruction: str, sandbox: SandboxEnvironment, llm: LLMProvider,
            editable_dir: Path, *, seed: int | None = None, max_turns: int = 30,
            max_trial_tokens: int = 128000, task_id: str = "",
            timeout_sec: float | None = None) -> RolloutArtifact:
    policy = (editable_dir / "policy.txt").read_text(encoding="utf-8").replace("{instruction}", instruction)
    res = llm.chat([ChatMessage(role="user", content=policy)], call_tag=f"rollout:{task_id}")
    sandbox.exec(res.content)
    return RolloutArtifact(
        steps=[RolloutStep(1, "a", "p", [{"keystrokes": res.content, "duration": 0.1}],
                           "", "", True, res.prompt_tokens, res.completion_tokens, 0, res.total_tokens)],
        total_turns=1, policy_tokens=res.total_tokens, subagent_tokens=0, total_tokens=res.total_tokens,
    )

def create_harness(package_dir: Path) -> AgentHarness:
  return DummyShellHarness(package_dir)
''',
          encoding="utf-8",
      )

      # Create 1 tiny canonical RRSI task
      tdir = tmp_root / "mini_task"
      (tdir / "tests").mkdir(parents=True)
      (tdir / "task.json").write_text(
          json.dumps({"task_id": "hello_task", "leak_tokens": ["MAGIC_42"]}),
          encoding="utf-8",
      )
      (tdir / "instruction.md").write_text(
          "Write OK to result.txt.", encoding="utf-8"
      )
      (tdir / "tests" / "verify.sh").write_text(
          '#!/usr/bin/env bash\ntest "$(cat result.txt 2>/dev/null)" = "OK"\n',
          encoding="utf-8",
      )
      task = load_task(tdir)

      def responder(tier, model_name, prompt, call_tag="general", **kwargs):
        del tier, model_name, kwargs
        if call_tag.startswith("propose:"):
          return json.dumps({
              "mutation_summary": "Switch policy prompt from DRAFT to VERIFIED mode",
              "edited_loci": ["policy_prompt"],
              "updates": {
                  "policy_prompt": "Solve: {instruction}\nMode: VERIFIED\n"
              },
          })
        if call_tag.startswith("critic:"):
          return json.dumps({"leakage_score": 0.0, "reasons": "Clean"})
        if "Mode: VERIFIED" in prompt:
          return "printf 'OK' > result.txt"
        return "printf 'DRAFT' > result.txt"

      second_harness = load_harness_plugin(custom_pkg)
      self.assertEqual(second_harness.name, "dummy-shell-v1")

      router = GeminiTieredRouter(
          config=GeminiModelConfig(api_key=None),
          simulated_responder=responder,
      )
      out_dir = tmp_root / "exp_out"
      executor = TrialExecutor(
          harness=second_harness,
          rollout_llm=router.scoped_provider("flash"),
          use_docker=False,
          allow_host_fallback=True,
          allowed_runs_root=out_dir / "runs",
      )
      opt = RRSIHarnessOptimizer(
          harness=second_harness,
          router=router,
          executor=executor,
          config=RRSIRegularizationConfig(
              total_rounds=1,
              candidates_per_round_m=1,
              enable_llm_simplicity_pruner=False,
          ),
          work_dir=out_dir,
      )
      champion, _ = opt.evolve(
          train_tasks=[task],
          num_iterations=1,
          selection_seeds=(0,),
          run_final_test=False,
      )
      self.assertEqual(champion.version, "H1")
      self.assertIn(
          "Mode: VERIFIED",
          (out_dir / "champion_editable" / "policy.txt").read_text(encoding="utf-8"),
      )

  def test_watchdog_timer_thread_extends_deadline_for_trial_thread_backoff(
      self,
  ) -> None:
    """Verifies `_on_solve_watchdog` on `threading.Timer` reads trial-thread backoff and extends deadline."""
    import io
    import time
    from unittest.mock import patch
    import urllib.error
    from rrsi_exp.contracts import ChatMessage

    with tempfile.TemporaryDirectory() as tmp:
      tmp_root = Path(tmp)
      custom_pkg = tmp_root / "backoff_harness"
      (custom_pkg / "editable").mkdir(parents=True)
      (custom_pkg / "editable" / "policy.txt").write_text(
          "Solve: {instruction}\n", encoding="utf-8"
      )
      (custom_pkg / "harness.py").write_text(
          '''from pathlib import Path
from typing import Any, Sequence
import time
from rrsi_exp.contracts import (
    AgentHarness, ChatMessage, EditableComponentSpec,
    LLMProvider, RolloutArtifact, RolloutStep, SandboxEnvironment,
)

class BackoffTestHarness(AgentHarness):
  def __init__(self, pkg_dir: Path):
    self._pkg_dir = pkg_dir

  @property
  def name(self) -> str:
    return "backoff-harness"

  @property
  def package_dir(self) -> Path:
    return self._pkg_dir

  def editable_components(self) -> Sequence[EditableComponentSpec]:
    return (EditableComponentSpec("policy_prompt", "policy.txt", "prompt", "d", "s"),)

  def validate_editable_state(self, editable_dir: Path) -> tuple[bool, str]:
    return True, "OK"

  def serialize_editable_state(self, editable_dir: Path) -> dict[str, Any]:
    return {}

  def apply_edits(self, parent_editable_dir: Path, target_editable_dir: Path,
                  proposal: dict[str, Any], allowed_loci: Sequence[str], max_skills_cap: int = 5) -> list[str]:
    self.clone_editable_dir(parent_editable_dir, target_editable_dir)
    return []

  def revert_locus(self, candidate_editable_dir: Path, parent_editable_dir: Path, locus_id: str) -> None:
    pass

  def solve(self, instruction: str, sandbox: SandboxEnvironment, llm: LLMProvider,
            editable_dir: Path, *, seed: int | None = None, max_turns: int = 30,
            max_trial_tokens: int = 128000, task_id: str = "",
            timeout_sec: float | None = None) -> RolloutArtifact:
    if "HANG_NO_BACKOFF" in instruction:
      time.sleep(0.55)
      return RolloutArtifact(steps=[], total_turns=0, policy_tokens=0, subagent_tokens=0, total_tokens=0)
    res = llm.chat([ChatMessage(role="user", content=instruction)], call_tag=f"rollout:{task_id}")
    sandbox.exec("printf 'OK' > done.txt")
    return RolloutArtifact(
        steps=[RolloutStep(1, "a", "p", [], "", "", True, 10, 5, 0, 15)],
        total_turns=1, policy_tokens=15, subagent_tokens=0, total_tokens=15,
    )

def create_harness(package_dir: Path) -> AgentHarness:
  return BackoffTestHarness(package_dir)
''',
          encoding="utf-8",
      )
      bh = load_harness_plugin(custom_pkg)
      state = HarnessEditableState(version="H0", editable_dir=bh.default_editable_dir)

      # Task has timeout_sec=0.20, grace=0.05 -> initial Timer fires at 0.25s on a separate thread!
      # Meanwhile `llm.chat` sleeps ~0.42s in 429 rate-limit backoff (> 0.25s initial Timer!).
      tdir = tmp_root / "fast_task"
      (tdir / "tests").mkdir(parents=True)
      (tdir / "task.json").write_text(
          json.dumps({"task_id": "wd_task", "timeout_sec": 0.20}), encoding="utf-8"
      )
      (tdir / "instruction.md").write_text("Write done.txt", encoding="utf-8")
      (tdir / "tests" / "verify.sh").write_text(
          '#!/usr/bin/env bash\ntest "$(cat done.txt 2>/dev/null)" = "OK"\n',
          encoding="utf-8",
      )
      # Note `load_task` casts `timeout_sec` to int; construct a sub-second `TaskSpec` copy for fast testing
      loaded = load_task(tdir)
      from dataclasses import replace
      fast_task = replace(loaded, timeout_sec=0.20)  # type: ignore[arg-type]

      router = GeminiTieredRouter(
          config=GeminiModelConfig(
              api_keys=["AIzaSyWatchdogKey0001"],
              max_retries=1,
              rate_limit_base_backoff_sec=0.35,
              verbose_failover=False,
          )
      )
      executor = TrialExecutor(
          harness=bh,
          rollout_llm=router.scoped_provider("flash"),
          use_docker=False,
          allow_host_fallback=True,
          allowed_runs_root=tmp_root / "runs",
      )
      executor._watchdog_grace_sec = 0.05
      executor._min_watchdog_sec = 0.15

      attempts = 0

      def fake_429_once(req, timeout=180.0):
        nonlocal attempts
        del timeout
        attempts += 1
        if attempts == 1:
          raise urllib.error.HTTPError(
              req.full_url, 429, "Too Many Requests", {}, io.BytesIO(b"quota")
          )
        payload = {
            "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 0},
        }
        return io.BytesIO(json.dumps(payload).encode("utf-8"))

      # Case A: ~0.42s of 429 backoff exceeds the 0.25s initial Timer, so `_on_solve_watchdog`
      # fires on the Timer thread, reads `backoff_holder.value >= 0.35s` cross-thread, extends
      # the deadline, and the trial PASSES (`reward=1.0`)!
      with patch("urllib.request.urlopen", side_effect=fake_429_once):
        rec_ok = executor.run_trial(
            state=state,
            task=fast_task,
            trial_run_dir=tmp_root / "runs" / "trial_backoff_ok",
        )
      self.assertTrue(rec_ok.passed, rec_ok.verification_message)
      self.assertEqual(rec_ok.reward, 1.0)
      self.assertFalse(rec_ok.infra_error)

      # Case B: `HANG_NO_BACKOFF` sleeps 0.55s with 0.0s backoff -> Timer fires at 0.25s and marks TIMEOUT!
      hang_task = replace(fast_task, instruction="HANG_NO_BACKOFF")
      rec_to = executor.run_trial(
          state=state,
          task=hang_task,
          trial_run_dir=tmp_root / "runs" / "trial_hang_timeout",
      )
      self.assertFalse(rec_to.passed)
      self.assertIn("TIMEOUT:", rec_to.verification_message)

  def test_upstream_compaction_trigger_proactive_keep_history_and_overflow_recovery(
      self,
  ) -> None:
    """Verifies upstream Harbor compaction & `ContextLengthExceededError` recovery semantics."""
    import importlib
    import sys
    from rrsi_exp.contracts import (
        ChatMessage,
        ExecResult,
        LLMContextOverflowError,
        LLMProvider,
        LLMResponse,
    )

    def _mk_res(txt: str, p: int, c: int) -> LLMResponse:
      return LLMResponse(
          content=txt,
          model_name="mock-flash",
          prompt_tokens=p,
          completion_tokens=c,
          thoughts_tokens=0,
          total_tokens=p + c,
          finish_reason="STOP",
          latency_ms=1.0,
      )

    if str(TERMINUS2_DIR.parent) not in sys.path:
      sys.path.insert(0, str(TERMINUS2_DIR.parent))
    agent_loop_mod = importlib.import_module("terminus2_base.agent_loop")
    loop = agent_loop_mod.Terminus2AgentLoop()

    # 1. Default `summarization_turn_threshold == 0` (no turn-23 forced compaction!)
    self.assertEqual(loop.summarization_turn_threshold, 0)
    self.assertEqual(loop.proactive_summarization_threshold, 8_000)

    class _MockTmuxSandbox:
      def __init__(self) -> None:
        self.is_docker = False
        self.workdir = "/workspace"

      def exec(self, command: str, timeout_sec: float = 10.0) -> ExecResult:
        del timeout_sec
        if "capture-pane" in command:
          return ExecResult(0, "root@box:/workspace# READY_SCREEN_TAIL\n", "")
        return ExecResult(0, "", "")

      def upload_dir(self, local_dir: Path, remote_dir: str) -> None:
        del local_dir, remote_dir

    class _MockLLM(LLMProvider):
      def __init__(self, context_window: int, fn):
        self._ctx = context_window
        self._fn = fn
        self.calls: list[tuple[str, list[ChatMessage]]] = []

      @property
      def model_name(self) -> str:
        return "mock-flash"

      @property
      def context_window_tokens(self) -> int:
        return self._ctx

      @property
      def max_output_tokens(self) -> int:
        return 4096

      def chat(
          self,
          messages,
          *,
          system_instruction=None,
          temperature=0.2,
          json_mode=False,
          seed=None,
          call_tag="general",
      ) -> LLMResponse:
        del system_instruction, temperature, json_mode, seed
        msg_list = list(messages)
        self.calls.append((call_tag, msg_list))
        return self._fn(call_tag, msg_list)

    done_json = json.dumps({
        "analysis": "ok",
        "plan": "finish",
        "commands": [],
        "task_complete": True,
    })
    cont_json = json.dumps({
        "analysis": "step",
        "plan": "keep going",
        "commands": [],
        "task_complete": False,
    })

    # 2. Run 25 turns under 128k context -> zero compactions (no turn-23 trigger!)
    def _25_turns(tag: str, msgs: list[ChatMessage]) -> LLMResponse:
      is_last = tag.endswith(":t24") or tag.endswith(":t25")
      txt = done_json if is_last else cont_json
      return _mk_res(txt, 200, 30)

    llm_25 = _MockLLM(128_000, _25_turns)
    art_25 = loop.run(
        instruction="Do 25 turns",
        sandbox=_MockTmuxSandbox(),  # type: ignore[arg-type]
        llm=llm_25,
        editable_dir=TERMINUS2_DIR / "editable",
        max_turns=25,
        task_id="t25",
    )
    self.assertEqual(art_25.total_turns, 25)
    self.assertEqual(art_25.summarization_count, 0)
    self.assertFalse(any(t.startswith("summarize:") for t, _ in llm_25.calls))

    # 3. Proactive summarization failure keeps full `messages` history intact (does NOT slice to first+last 4!)
    def _proactive_fail(tag: str, msgs: list[ChatMessage]) -> LLMResponse:
      if tag.startswith("summarize:"):
        raise RuntimeError("Simulated summarizer subagent glitch")
      # Turns 1..4 accumulate 8 messages (`len(messages) == 8 > 5`), and Turn 4 reports 121,000 prompt tokens
      # so Turn 5 sees `free_tokens = 128,000 - 121,050 = 6,950 < 8,000` -> triggers proactive summarization!
      if tag.endswith(":t4"):
        return _mk_res(cont_json, 121_000, 50)
      if tag.endswith(":t5") or tag.endswith(":t6"):
        return _mk_res(done_json, 121_200, 50)
      return _mk_res(cont_json, 1000, 50)

    llm_pf = _MockLLM(128_000, _proactive_fail)
    art_pf = loop.run(
        instruction="Test proactive failure keeps history",
        sandbox=_MockTmuxSandbox(),  # type: ignore[arg-type]
        llm=llm_pf,
        editable_dir=TERMINUS2_DIR / "editable",
        max_turns=6,
        task_id="pf",
    )
    t5_msgs = [msgs for tag, msgs in llm_pf.calls if tag.endswith(":t5")][0]
    # 4 prior turns * 2 + 1 new user prompt = 9 messages (NOT truncated to 1 + 4 + 1 = 6!)
    self.assertEqual(len(t5_msgs), 9)
    self.assertEqual(art_pf.summarization_count, 0)

    # 4. Reactive `LLMContextOverflowError` recovery ladder:
    #    Unwinds recent pairs until >= 4000 free tokens, tries Fallback 1 (fails) -> Fallback 2 ("Briefly continue...") -> recovers!
    def _overflow_fb2(tag: str, msgs: list[ChatMessage]) -> LLMResponse:
      if tag.endswith(":t1"):
        return _mk_res(cont_json, 5_000, 1_000)
      if tag.endswith(":t2"):
        # History after Turn 2 is 9,000 tokens out of 12,000 (`free = 3,000 < 4,000`), so unwind drops Turn 2 pair!
        return _mk_res(cont_json, 8_000, 1_000)
      if tag.endswith(":t3"):
        raise LLMContextOverflowError("Prompt exceeded 12k window")
      if "step1_summary" in tag:
        raise LLMContextOverflowError("Step 1 summary still too long")
      if "fallback_short" in tag:
        self.assertIn("Briefly continue this task:", msgs[0].content)
        self.assertIn("READY_SCREEN_TAIL", msgs[0].content)
        return _mk_res("Run final check and mark complete.", 80, 20)
      if tag.endswith(":t3:overflow_recovered"):
        # Turn 2 pair was unwound (`len(messages) == 2` from Turn 1) + 1 summary prompt = 3 messages
        self.assertEqual(len(msgs), 3)
        self.assertIn("Summary: Run final check and mark complete.", msgs[-1].content)
        return _mk_res(done_json, 500, 40)
      return _mk_res(done_json, 600, 40)

    llm_ov2 = _MockLLM(12_000, _overflow_fb2)
    art_ov2 = loop.run(
        instruction="Recover from context overflow",
        sandbox=_MockTmuxSandbox(),  # type: ignore[arg-type]
        llm=llm_ov2,
        editable_dir=TERMINUS2_DIR / "editable",
        max_turns=5,
        task_id="ov2",
    )
    self.assertFalse(art_ov2.hit_token_cap)
    self.assertFalse(art_ov2.infra_error)
    self.assertEqual(art_ov2.summarization_count, 1)
    self.assertEqual(art_ov2.total_turns, 4)

    # 5. Fallback 3 (screen fallback when both Fallback 1 and Fallback 2 fail) also recovers!
    def _overflow_fb3(tag: str, msgs: list[ChatMessage]) -> LLMResponse:
      if tag.endswith(":t1"):
        raise LLMContextOverflowError("Turn 1 huge output")
      if tag.startswith("summarize:"):
        raise LLMContextOverflowError("Short summary also failed")
      if tag.endswith(":t1:overflow_recovered"):
        self.assertIn("Current state:", msgs[-1].content)
        self.assertIn("READY_SCREEN_TAIL", msgs[-1].content)
        return _mk_res(done_json, 100, 30)
      return _mk_res(done_json, 150, 30)

    llm_ov3 = _MockLLM(12_000, _overflow_fb3)
    art_ov3 = loop.run(
        instruction="Fallback 3 test",
        sandbox=_MockTmuxSandbox(),  # type: ignore[arg-type]
        llm=llm_ov3,
        editable_dir=TERMINUS2_DIR / "editable",
        max_turns=3,
        task_id="ov3",
    )
    self.assertFalse(art_ov3.hit_token_cap)
    self.assertEqual(art_ov3.total_turns, 2)

  def test_verifier_uv_cache_rewrite_and_504_infra_detection(self) -> None:
    from rrsi_exp.sandbox import (
        _detect_verifier_infra_error,
        _rewrite_verify_script_for_cached_uv,
    )

    tb2_script = (
        "#!/bin/bash\n"
        "# Install curl\n"
        "apt-get update\n"
        "apt-get install -y curl\n\n"
        "# Install uv\n"
        "curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh\n"
        "source $HOME/.local/bin/env\n"
        "uvx -p 3.13 -w pytest==8.4.1 -w pytest-json-ctrf==0.3.5 "
        "pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA\n"
        "if [ $? -eq 0 ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi\n"
    )
    rewritten = _rewrite_verify_script_for_cached_uv(tb2_script)
    self.assertIn(
        "if ! command -v uv >/dev/null 2>&1; then curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh; fi",
        rewritten,
    )
    self.assertIn(
        "if ! command -v uv >/dev/null 2>&1 && ! command -v curl >/dev/null 2>&1; then",
        rewritten,
    )

    # Preserve non-curl apt installs (e.g. git-multibranch `expect`)
    expect_script = (
        "#!/bin/bash\n"
        "apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y expect curl\n"
        "curl -LsSf https://astral.sh/uv/0.9.5/install.sh | sh\n"
    )
    rewritten_expect = _rewrite_verify_script_for_cached_uv(expect_script)
    self.assertIn("apt-get install -y expect curl", rewritten_expect)

    # Exact GitHub 504 / missing uvx log from pilot run -> must be flagged as infra_error=True
    gh_504_log = (
        "exit_code=0\nstdout:\nfailed to download https://github.com/astral-sh/uv/releases/download/0.9.5/uv.tar.gz\n"
        "stderr:\ncurl: (22) The requested URL returned error: 504\n/tests/test.sh: line 19: uvx: command not found"
    )
    is_infra, msg = _detect_verifier_infra_error(
        verify_script_text=tb2_script,
        combined_log=gh_504_log,
        passed=False,
        ctrf_exists=False,
    )
    self.assertTrue(is_infra)
    self.assertIn("uvx: command not found", msg)

    # When pytest actually completed and wrote ctrf.json, even a log mentioning 503/504 is a real test failure
    is_infra_real, _ = _detect_verifier_infra_error(
        verify_script_text=tb2_script,
        combined_log="exit_code=0\nstdout:\nFAILED test_api - got 503 Service Unavailable\n",
        passed=False,
        ctrf_exists=True,
    )
    self.assertFalse(is_infra_real)

  def test_json_parser_fenced_blocks_and_multiline_control_chars(self) -> None:
    """Verifies fenced ```json blocks & raw literal newlines inside strings parse with zero warnings/errors."""
    from harnesses.terminus2_base.json_parser import TerminusJSONPlainParser

    parser = TerminusJSONPlainParser()

    # 1. Outer ```json ... ``` fence + raw unescaped literal newline inside `"analysis"` + `"compact_context": true`
    fenced_multiline = (
        "```json\n"
        "{\n"
        '  "analysis": "Line 1 of analysis\nLine 2 with raw newline",\n'
        '  "plan": "Step A\nStep B",\n'
        '  "commands": [{"keystrokes": "ls -la\\n", "duration": 1.0}],\n'
        '  "task_complete": false,\n'
        '  "compact_context": true\n'
        "}\n"
        "```"
    )
    res = parser.parse_response(fenced_multiline)
    self.assertEqual(res.error, "")
    self.assertEqual(res.warning, "")
    self.assertTrue(res.compact_context)
    self.assertEqual(len(res.commands), 1)
    self.assertIn("Line 2 with raw newline", res.analysis)

    # 2. Plain ``` ... ``` fence without language tag also unwraps cleanly with zero warnings
    plain_fenced = (
        "```\n"
        '{"analysis": "ok", "plan": "run", "commands": [], "task_complete": true}\n'
        "```"
    )
    res_plain = parser.parse_response(plain_fenced)
    self.assertEqual(res_plain.error, "")
    self.assertEqual(res_plain.warning, "")
    self.assertTrue(res_plain.is_task_complete)

    # 3. Genuine non-fence prose before JSON still emits extra-text warning
    prose_wrapped = (
        "Here is my JSON response:\n"
        '{"analysis": "ok", "plan": "run", "commands": [], "task_complete": false}'
    )
    res_prose = parser.parse_response(prose_wrapped)
    self.assertEqual(res_prose.error, "")
    self.assertIn("Extra text detected before JSON object", res_prose.warning)

    # 4. Invalid backslash escapes (`\x27`, `\d`), unescaped inner quotes / embedded JSON in `"analysis"`,
    #    and `ke5trokes` command-key typo all auto-repair cleanly without losing commands!
    tricky_response = (
        "```json\n"
        "{\n"
        '  "analysis": "Curl returned `{"confidence":0.99,"sentiment":"positive"}` and regex `\\d{4}` with `data[\\x27pos\\x27]`.",\n'
        '  "plan": "Run next check",\n'
        '  "commands": [{"ke5trokes": "ls -la\\n", "duration": 0.5}],\n'
        '  "task_complete": false\n'
        "}\n"
        "```"
    )
    res_tricky = parser.parse_response(tricky_response)
    self.assertEqual(res_tricky.error, "")
    self.assertEqual(len(res_tricky.commands), 1)
    self.assertEqual(res_tricky.commands[0].keystrokes, "ls -la\n")

  def test_quantile_budget_hud_voluntary_compaction_and_io_caps(self) -> None:
    """Verifies `<50%` silent HUD, `50%/75%/90%` ephemeral HUD, voluntary compaction, and separate I/O caps."""
    from harnesses.terminus2_base.agent_loop import Terminus2AgentLoop
    from rrsi_exp.contracts import (
        ChatMessage,
        ExecResult,
        LLMProvider,
        LLMResponse,
    )

    loop = Terminus2AgentLoop()

    # 1. Direct unit check on quantile thresholds (`<50%`, `50%`, `75%`, `90%`)
    self.assertEqual(
        loop._build_dynamic_budget_hud(
            turn_idx=10,
            max_turns=60,
            trial_input_tokens=200_000,
            max_input_tokens=2_000_000,
            trial_output_tokens=40_000,
            max_output_tokens=500_000,
            total_used_tokens=240_000,
            max_trial_tokens=2_500_000,
            active_ctx_tokens=15_000,
            context_window_tokens=128_000,
        ),
        "",
    )
    hud_50 = loop._build_dynamic_budget_hud(
        turn_idx=31,  # 30/60 = 50%
        max_turns=60,
        trial_input_tokens=600_000,
        max_input_tokens=2_000_000,
        trial_output_tokens=100_000,
        max_output_tokens=500_000,
        total_used_tokens=700_000,
        max_trial_tokens=2_500_000,
        active_ctx_tokens=20_000,
        context_window_tokens=128_000,
    )
    self.assertIn("[SESSION BUDGET TELEMETRY — >=50% SESSION BUDGET USED]", hud_50)
    self.assertIn("30/60 used (30 remaining)", hud_50)
    self.assertIn("compact_context", hud_50)

    hud_75 = loop._build_dynamic_budget_hud(
        turn_idx=10,
        max_turns=60,
        trial_input_tokens=1_500_000,  # 75% of 2M input cap!
        max_input_tokens=2_000_000,
        trial_output_tokens=100_000,
        max_output_tokens=500_000,
        total_used_tokens=1_600_000,
        max_trial_tokens=2_500_000,
        active_ctx_tokens=25_000,
        context_window_tokens=128_000,
    )
    self.assertIn("[SESSION BUDGET WARNING — >=75% SESSION BUDGET USED]", hud_75)

    hud_90 = loop._build_dynamic_budget_hud(
        turn_idx=12,
        max_turns=60,
        trial_input_tokens=400_000,
        max_input_tokens=2_000_000,
        trial_output_tokens=460_000,  # 92% of 500K output cap!
        max_output_tokens=500_000,
        total_used_tokens=860_000,
        max_trial_tokens=2_500_000,
        active_ctx_tokens=18_000,
        context_window_tokens=128_000,
    )
    self.assertIn("[CRITICAL BUDGET ALERT — >=90% SESSION BUDGET USED", hud_90)

    # 2. End-to-end loop check: ephemeral HUD (not stacked in history) + voluntary `"compact_context": true`
    class _MiniSandbox:
      is_docker = False
      workdir = "/workspace"

      def exec(self, command: str, timeout_sec: float = 10.0) -> ExecResult:
        del timeout_sec
        if "capture-pane" in command:
          return ExecResult(0, "CMD_OUT_MARKER_42\n", "")
        return ExecResult(0, "", "")

      def upload_dir(self, local_dir: Path, remote_dir: str) -> None:
        del local_dir, remote_dir

    class _MiniLLM(LLMProvider):
      def __init__(self, fn):
        self._fn = fn
        self.calls: list[tuple[str, list[ChatMessage]]] = []

      @property
      def model_name(self) -> str:
        return "mock-3.5-flash"

      @property
      def context_window_tokens(self) -> int:
        return 128_000

      @property
      def max_output_tokens(self) -> int:
        return 8192

      def chat(self, messages, *, call_tag="general", **kwargs) -> LLMResponse:
        del kwargs
        msg_list = list(messages)
        self.calls.append((call_tag, msg_list))
        return self._fn(call_tag, msg_list)

    def _mk(content: str, p_tok: int, c_tok: int, th_tok: int = 0) -> LLMResponse:
      return LLMResponse(
          content=content,
          prompt_tokens=p_tok,
          completion_tokens=c_tok,
          thoughts_tokens=th_tok,
          total_tokens=p_tok + c_tok + th_tok,
          model_name="mock-3.5-flash",
          finish_reason="STOP",
          latency_ms=1.0,
      )

    step_json = json.dumps({
        "analysis": "exploring",
        "plan": "continue",
        "commands": [{"keystrokes": "echo hi\n", "duration": 0.05}],
        "task_complete": False,
    })
    compact_json = json.dumps({
        "analysis": "context growing, compacting voluntarily",
        "plan": "compact and finish",
        "commands": [{"keystrokes": "echo before_compact\n", "duration": 0.05}],
        "task_complete": False,
        "compact_context": True,
    })
    done_json = json.dumps({
        "analysis": "done",
        "plan": "complete",
        "commands": [],
        "task_complete": True,
    })

    def _voluntary_and_ephemeral_fn(tag: str, msgs: list[ChatMessage]) -> LLMResponse:
      if tag.startswith("summarize:"):
        return _mk("Compacted QA summary", 500, 100)
      if tag.endswith(":t1"):
        # Turn 1 (0/4 = 0%): must be silent!
        self.assertNotIn("[SESSION BUDGET", msgs[-1].content)
        return _mk(step_json, 3_000, 500)
      if tag.endswith(":t2"):
        # Turn 2 (1/4 = 25%): still <50%, must be silent!
        self.assertNotIn("[SESSION BUDGET", msgs[-1].content)
        return _mk(compact_json, 5_500, 500)
      if tag.endswith(":t3"):
        # Turn 3 (2/4 = 50%): voluntary compaction ran BEFORE Turn 3, AND 50% HUD is injected on Turn 3!
        self.assertIn("[SESSION BUDGET TELEMETRY", msgs[-1].content)
        self.assertIn("Latest terminal output before compaction:", msgs[-1].content)
        # Prior messages in history must NOT contain any `[SESSION BUDGET` HUD text
        for prior_m in msgs[:-1]:
          self.assertNotIn("[SESSION BUDGET", prior_m.content)
        return _mk(done_json, 2_000, 200)
      if tag.endswith(":t4"):
        # Turn 4 (3/4 = 75%): Turn 3's `[SESSION BUDGET TELEMETRY` must NOT have been saved into `msgs[-3]`!
        for prior_m in msgs[:-1]:
          self.assertNotIn("[SESSION BUDGET", prior_m.content)
        self.assertIn("[SESSION BUDGET WARNING", msgs[-1].content)
        return _mk(done_json, 2_200, 200)
      return _mk(done_json, 1_000, 100)

    llm_vol = _MiniLLM(_voluntary_and_ephemeral_fn)
    art_vol = loop.run(
        instruction="Test voluntary compaction and ephemeral HUD",
        sandbox=_MiniSandbox(),  # type: ignore[arg-type]
        llm=llm_vol,
        editable_dir=TERMINUS2_DIR / "editable",
        max_turns=4,
        task_id="vol1",
    )
    self.assertEqual(art_vol.summarization_count, 1)
    self.assertTrue(art_vol.steps[2].summarization_triggered)
    self.assertFalse(art_vol.hit_token_cap)

    # 3. Separate `max_output_tokens` ceiling stops runaway thoughts/completion tokens cleanly
    def _high_output_fn(tag: str, msgs: list[ChatMessage]) -> LLMResponse:
      del tag, msgs
      return _mk(step_json, p_tok=1_000, c_tok=2_000, th_tok=4_000)  # 6,000 output tokens/turn

    llm_out_cap = _MiniLLM(_high_output_fn)
    art_out_cap = loop.run(
        instruction="Test output token cap",
        sandbox=_MiniSandbox(),  # type: ignore[arg-type]
        llm=llm_out_cap,
        editable_dir=TERMINUS2_DIR / "editable",
        max_turns=60,
        max_input_tokens=2_000_000,
        max_output_tokens=10_000,
        max_trial_tokens=2_500_000,
        task_id="outcap",
    )
    self.assertTrue(art_out_cap.hit_token_cap)
    self.assertEqual(art_out_cap.total_turns, 2)  # 6,000 + 6,000 = 12,000 >= 10,000 cap!


if __name__ == "__main__":
  unittest.main()
