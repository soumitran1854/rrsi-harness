"""Unit tests for Live Step Streaming, Step Context Telemetry & `telemetry_ui.py` HTTP API."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from rrsi_exp.contracts import (
    HarnessEditableState,
    load_harness_plugin,
    load_trajectory_record,
)
from rrsi_exp.llm_client import GeminiModelConfig, GeminiTieredRouter
from rrsi_exp.rrsi_optimizer import RRSIRegularizationConfig
from rrsi_exp.sandbox import TrialExecutor
from rrsi_exp.task_loader import load_tasks_from_dir
from rrsi_exp.telemetry_ui import create_ui_server
from rrsi_exp.testing.simulator import SimulatedTieredGeminiResponder


REPO_ROOT = Path(__file__).resolve().parents[1]
TERMINUS2_DIR = REPO_ROOT / "harnesses" / "terminus2_base"


class TestTelemetryCaptureAndWebUI(unittest.TestCase):

  def test_defaults_flash_model_and_trial_token_budget(self) -> None:
    cfg = GeminiModelConfig(api_key=None)
    self.assertEqual(cfg.rollout_model, "gemini-3.5-flash-lite")
    self.assertEqual(cfg.critic_model, "gemini-3.8-flash")
    self.assertEqual(cfg.proposer_model, "gemini-3.1-pro-preview")
    reg = RRSIRegularizationConfig()
    self.assertEqual(reg.proposer_tier, "proposer")
    self.assertEqual(reg.critic_tier, "critic")
    self.assertEqual(reg.analyst_tier, "critic")
    self.assertEqual(reg.max_turns_per_trial, 60)
    self.assertEqual(reg.max_input_tokens, 2_000_000)
    self.assertEqual(reg.max_output_tokens, 500_000)
    self.assertEqual(reg.max_trial_tokens, 2_500_000)

  def test_trial_streams_live_per_turn_snapshots_and_ui_serves_it(self) -> None:
    harness = load_harness_plugin(TERMINUS2_DIR)
    tasks = load_tasks_from_dir(REPO_ROOT / "tasks" / "sample_suite" / "train")

    with tempfile.TemporaryDirectory() as tmp:
      exp_root = Path(tmp) / "experiments"
      exp_dir = exp_root / "unit_test_run"
      trial_dir = exp_dir / "runs" / "train_H0" / f"{tasks[0].task_id}_s0"
      traj_path = trial_dir / "trajectory.json"

      observed_mid_run_snapshots: list[tuple[str, int, int]] = []
      base_responder = SimulatedTieredGeminiResponder()

      def observing_responder(**kwargs):
        # On Turn 2+, `trajectory.json` MUST already exist on disk with `status == "running"`!
        if traj_path.is_file():
          mid_rec = load_trajectory_record(traj_path)
          if mid_rec is not None:
            observed_mid_run_snapshots.append(
                (mid_rec.status, len(mid_rec.steps), len(mid_rec.llm_calls))
            )
        return base_responder(**kwargs)

      router = GeminiTieredRouter(
          config=GeminiModelConfig(api_key=None),
          simulated_responder=observing_responder,
      )
      executor = TrialExecutor(
          harness=harness,
          rollout_llm=router.scoped_provider("flash"),
          use_docker=False,
          allow_host_fallback=True,
          allowed_runs_root=exp_dir / "runs",
      )
      state = HarnessEditableState(
          version="H0",
          editable_dir=harness.default_editable_dir,
      )
      rec = executor.run_trial(
          state=state,
          task=tasks[0],
          trial_run_dir=trial_dir,
          seed=0,
          max_turns=6,
      )

      # Verify live intermediate `status="running"` snapshots were streamed turn-by-turn
      self.assertGreaterEqual(len(observed_mid_run_snapshots), 2)
      self.assertEqual(observed_mid_run_snapshots[0], ("running", 0, 0))
      self.assertEqual(observed_mid_run_snapshots[1], ("running", 1, 1))
      self.assertEqual(rec.status, "completed")
      self.assertTrue(rec.updated_at_utc)

      # Verify exact step-by-step context & LLM call capture
      self.assertGreaterEqual(len(rec.steps), 2)
      self.assertEqual(len(rec.llm_calls), len(rec.steps))
      self.assertTrue(rec.instruction)
      self.assertEqual(rec.steps[0].context_message_count, 1)
      self.assertEqual(rec.steps[1].context_message_count, 3)
      self.assertTrue(rec.steps[0].prompt_sent)
      self.assertTrue(rec.steps[0].raw_llm_response)
      self.assertEqual(len(rec.llm_calls[0]["request_messages"]), 1)
      self.assertEqual(len(rec.llm_calls[1]["request_messages"]), 3)

      # Spin up ephemeral UI HTTP server on port 0 and test JSON endpoints + path security
      server = create_ui_server(
          host="127.0.0.1",
          port=0,
          experiments_dir=exp_root,
          repo_root=REPO_ROOT,
      )
      port = server.server_address[1]
      thread = threading.Thread(target=server.serve_forever, daemon=True)
      thread.start()
      try:
        base_url = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base_url}/") as r_html:
          html = r_html.read().decode("utf-8")
          self.assertIn("RRSI Trajectory &amp; Telemetry Inspector", html)
          self.assertIn("theme-toggle-btn", html)
          self.assertIn("theme-icon-moon", html)
          self.assertIn("theme-icon-sun", html)
          self.assertIn("view-tab-calls", html)
          self.assertIn("view-tab-keys", html)
          self.assertIn("keys-stage", html)
          self.assertIn("sidebar-toggle-btn", html)
          self.assertIn("growth-story-heading", html)
          self.assertNotIn("detail-tab-growth", html)
          self.assertIn("verifier-detail-heading", html)
          self.assertIn("turn-dist-card", html)

        with urllib.request.urlopen(f"{base_url}/api/experiments") as r_exps:
          exps = json.loads(r_exps.read().decode("utf-8"))["experiments"]
          self.assertEqual(len(exps), 1)
          self.assertEqual(exps[0]["name"], "unit_test_run")
          self.assertEqual(exps[0]["running_trials"], 0)

        with urllib.request.urlopen(
            f"{base_url}/api/experiment?name=unit_test_run"
        ) as r_det:
          det = json.loads(r_det.read().decode("utf-8"))
          self.assertEqual(len(det["trials"]), 1)
          self.assertEqual(det["trials"][0]["status"], "completed")
          rel_path = det["trials"][0]["rel_trajectory_path"]

        with urllib.request.urlopen(
            f"{base_url}/api/trajectory?path={rel_path}"
        ) as r_traj:
          payload = json.loads(r_traj.read().decode("utf-8"))
          self.assertEqual(payload["trajectory"]["task_id"], tasks[0].task_id)
          self.assertEqual(payload["trajectory"]["status"], "completed")
          self.assertIn("1_prompt/system_prompt.txt", payload["editable_files"])
          self.assertEqual(
              len(payload["trajectory"]["llm_calls"][1]["request_messages"]), 3
          )

        # Path traversal attempt MUST return HTTP 400
        with self.assertRaises(urllib.error.HTTPError) as ctx:
          urllib.request.urlopen(
              f"{base_url}/api/trajectory?path=../../pyproject.toml"
          )
        self.assertEqual(ctx.exception.code, 400)
      finally:
        server.shutdown()
        server.server_close()

  def test_meta_llm_calls_live_persistence_and_broken_pipe_silence(self) -> None:
    import io
    import socket
    from contextlib import redirect_stderr
    from rrsi_exp.telemetry_ui import build_experiment_detail

    with tempfile.TemporaryDirectory() as tmp:
      exp_root = Path(tmp) / "experiments"
      exp_dir = exp_root / "meta_test_exp"
      slot_dir = exp_dir / "rounds" / "round_01" / "slot_1_H1"
      slot_dir.mkdir(parents=True, exist_ok=True)
      (slot_dir / "diff_vs_parent.patch").write_text("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n+new\n")
      (slot_dir / "gate_decision.json").write_text(
          json.dumps({
              "audit_entry": {
                  "iteration": 1,
                  "candidate_slot": 1,
                  "parent_version": "H0",
                  "candidate_version": "H1",
                  "accepted": True,
                  "promoted_to_incumbent": True,
                  "leakage_score": 0.0,
              }
          })
      )

      router = GeminiTieredRouter(
          config=GeminiModelConfig(api_key=None),
          simulated_responder=SimulatedTieredGeminiResponder(),
      )
      router.meta_log_path = exp_dir / "meta_llm_calls.jsonl"
      router.generate(tier="critic", prompt="Analyze failures", call_tag="analyze:H0:r1")
      router.generate(tier="proposer", prompt="Propose H1", call_tag="propose:H0->H1")
      router.generate(tier="critic", prompt="Audit H1 diff", call_tag="critic:H1")
      router.generate(tier="rollout", prompt="Rollout turn", call_tag="rollout:t1:t2:s0:t1")

      lines = [
          json.loads(l)
          for l in router.meta_log_path.read_text(encoding="utf-8").splitlines()
          if l.strip()
      ]
      self.assertEqual(
          [(x["call_tag"], x["tier"]) for x in lines],
          [
              ("analyze:H0:r1", "critic"),
              ("propose:H0->H1", "proposer"),
              ("critic:H1", "critic"),
          ],
      )

      det = build_experiment_detail(exp_root, REPO_ROOT, "meta_test_exp")
      self.assertEqual(len(det["round_patches"]), 1)
      rp = det["round_patches"][0]
      self.assertEqual(rp["analyst_call"]["call_tag"], "analyze:H0:r1")
      self.assertEqual(rp["slots"][0]["proposer_call"]["call_tag"], "propose:H0->H1")
      self.assertEqual(rp["slots"][0]["critic_call"]["call_tag"], "critic:H1")

      # Verify abrupt client socket close (RST / BrokenPipe) produces zero stderr traceback
      err_buf = io.StringIO()
      server = create_ui_server(
          host="127.0.0.1",
          port=0,
          experiments_dir=exp_root,
          repo_root=REPO_ROOT,
      )
      port = server.server_address[1]
      thread = threading.Thread(target=server.serve_forever, daemon=True)
      thread.start()
      try:
        with redirect_stderr(err_buf):
          for _ in range(5):
            sock = socket.create_connection(("127.0.0.1", port), timeout=2.0)
            sock.setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00"
            )
            sock.sendall(b"GET /api/experiment?name=meta_test_exp HTTP/1.1\r\nHost: localhost\r\n\r\n")
            sock.close()
          # Server must still answer normal requests cleanly immediately afterward
          with urllib.request.urlopen(
              f"http://127.0.0.1:{port}/api/experiment?name=meta_test_exp"
          ) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(payload["experiment_name"], "meta_test_exp")
        self.assertNotIn("Traceback", err_buf.getvalue())
        self.assertNotIn("BrokenPipeError", err_buf.getvalue())
      finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
  unittest.main()
