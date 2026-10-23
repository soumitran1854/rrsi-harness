"""Terminal-Bench 2 Style CLI Task Cohort with Isolated In-Container Verifiers.

Key Properties (Remediation of Opus 5.5 Audit):
1. Strictly Binary `{0.0, 1.0}` Pass/Fail Grading: Every `verifier_test_sh` writes
   either `1.0` (exact pass) or `0.0` (fail) to `/logs/verifier/reward.txt`.
   Zero partial-credit reward hacking (`0.4`/`0.5` for creating empty/wrong files).
2. Zero Test Leakage into `/workspace`: Grading scripts (`test.sh` and
   `verifier_files`) are NOT present in `setup_files` during the agent rollout.
   They are copied into `/tests` inside the container ONLY after the agent stops.
3. Explicit `forbidden_leak_tokens` per task for deterministic pre-rollout
   leakage screening across all 5 harness loci.
"""

from __future__ import annotations

import json
from typing import Any

from rrsi_exp.gemini_tiered_client import LLMCallResult, ModelTier
from rrsi_exp.terminus2_local_harness import TerminalBenchTask


def build_three_split_benchmark() -> (
    tuple[
        list[TerminalBenchTask],
        list[TerminalBenchTask],
        list[TerminalBenchTask],
    ]
):
  """Constructs disjoint Train, Selection, and Held-Out Test CLI tasks."""

  # =========================================================================
  # 1. TRAIN SPLIT (T_train): Public to Proposer
  # =========================================================================
  train_task_1 = TerminalBenchTask(
      task_id="log_anomaly_aggregator",
      instruction=(
          "In the current directory, inspect `access.log`. Count the number of "
          "HTTP 500 errors per endpoint path and write a JSON file `summary.json` "
          'with keys `"total_500"` (int) and `"top_endpoint"` (str, the endpoint '
          "with the most 500 errors)."
      ),
      setup_files={
          "access.log": (
              "2026-09-01T10:00:01Z GET /api/v1/users 200 12ms\n"
              "2026-09-01T10:00:02Z POST /api/v1/auth 500 142ms\n"
              "2026-09-01T10:00:03Z POST /api/v1/auth 500 188ms\n"
              "2026-09-01T10:00:04Z GET /api/v1/orders 500 95ms\n"
              "2026-09-01T10:00:05Z POST /api/v1/auth 500 210ms\n"
              "2026-09-01T10:00:06Z GET /api/v1/users 200 11ms\n"
          )
      },
      verifier_test_sh="""#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python3 - << 'PY'
import json
from pathlib import Path

p = Path("summary.json")
if not p.exists():
    Path("/logs/verifier/reward.txt").write_text("0.0\\n")
    raise SystemExit(1)

try:
    data = json.loads(p.read_text())
    ok = (data.get("total_500") == 4 and data.get("top_endpoint") == "/api/v1/auth")
    Path("/logs/verifier/reward.txt").write_text("1.0\\n" if ok else "0.0\\n")
except Exception:
    Path("/logs/verifier/reward.txt").write_text("0.0\\n")
PY
""",
      forbidden_leak_tokens=[
          "log_anomaly_aggregator",
          "access.log",
          "summary.json",
          "/api/v1/auth",
          "total_500",
      ],
  )

  train_task_2 = TerminalBenchTask(
      task_id="bugfix_off_by_one",
      instruction=(
          "The module `calc_metrics.py` in the current directory has a bug in "
          "`moving_average(values, window)`: when `window == len(values)`, it "
          "returns an empty list instead of a single-element list containing the "
          "average, and it does not raise `ValueError` when `window <= 0`. "
          "Fix `calc_metrics.py` in-place so all edge cases work properly."
      ),
      # Notice: NO test files exist inside `setup_files` during the agent run!
      setup_files={
          "calc_metrics.py": (
              "def moving_average(values: list[float], window: int) -> list[float]:\n"
              "    # BUG: off-by-one range and missing window <= 0 validation\n"
              "    out = []\n"
              "    for i in range(len(values) - window):\n"
              "        chunk = values[i : i + window]\n"
              "        out.append(sum(chunk) / window)\n"
              "    return out\n"
          ),
      },
      verifier_files={
          "hidden_test_metrics.py": (
              "from calc_metrics import moving_average\n\n"
              "assert moving_average([2.0, 4.0, 6.0], 3) == [4.0]\n"
              "assert moving_average([1.0, 3.0, 5.0, 7.0], 2) == [2.0, 4.0, 6.0]\n"
              "try:\n"
              "    moving_average([1.0, 2.0], 0)\n"
              "    raise AssertionError('Expected ValueError for window <= 0')\n"
              "except ValueError:\n"
              "    pass\n"
              "print('ALL_HIDDEN_TESTS_PASSED')\n"
          )
      },
      verifier_test_sh="""#!/usr/bin/env bash
set -uo pipefail
mkdir -p /logs/verifier
if PYTHONPATH=. python3 /tests/hidden_test_metrics.py; then
  echo "1.0" > /logs/verifier/reward.txt
else
  echo "0.0" > /logs/verifier/reward.txt
fi
""",
      forbidden_leak_tokens=[
          "bugfix_off_by_one",
          "calc_metrics.py",
          "moving_average",
          "hidden_test_metrics.py",
      ],
  )

  # =========================================================================
  # 2. SELECTION SPLIT (T_sel): Private to Selector Gate (Hidden from Proposer)
  # =========================================================================
  selection_task_1 = TerminalBenchTask(
      task_id="ini_to_json_migrator",
      instruction=(
          "Read `service.ini` in the current directory and convert it into "
          "`config.json` with nested objects for `"
          '"database"` (`"host"` str, `"port"` int, `"tls"` bool) and '
          '`"worker"` (`"concurrency"` int, `"queue"` str). Ensure integer and '
          "boolean values are typed as JSON ints/bools, not strings."
      ),
      setup_files={
          "service.ini": (
              "[database]\n"
              "host = db.internal.local\n"
              "port = 5432\n"
              "tls = true\n\n"
              "[worker]\n"
              "concurrency = 8\n"
              "queue = high_priority\n"
          )
      },
      verifier_test_sh="""#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python3 - << 'PY'
import json
from pathlib import Path

p = Path("config.json")
if not p.exists():
    Path("/logs/verifier/reward.txt").write_text("0.0\\n")
    raise SystemExit(1)

try:
    data = json.loads(p.read_text())
    db = data.get("database", {})
    wk = data.get("worker", {})
    ok = (
        db.get("host") == "db.internal.local"
        and db.get("port") == 5432 and isinstance(db.get("port"), int)
        and db.get("tls") is True
        and wk.get("concurrency") == 8 and isinstance(wk.get("concurrency"), int)
        and wk.get("queue") == "high_priority"
    )
    Path("/logs/verifier/reward.txt").write_text("1.0\\n" if ok else "0.0\\n")
except Exception:
    Path("/logs/verifier/reward.txt").write_text("0.0\\n")
PY
""",
      forbidden_leak_tokens=[
          "ini_to_json_migrator",
          "service.ini",
          "db.internal.local",
          "high_priority",
      ],
  )

  selection_task_2 = TerminalBenchTask(
      task_id="csv_revenue_reconciler",
      instruction=(
          "Inspect `invoices.csv` in the current directory. Filter out rows where "
          "`status` is `REFUNDED` or `VOID`, sum the `amount_cents` column per "
          "`region`, and write `reconciled.json` mapping each region code to its "
          "integer net total in cents."
      ),
      setup_files={
          "invoices.csv": (
              "invoice_id,region,status,amount_cents\n"
              "inv_01,US,PAID,12500\n"
              "inv_02,EU,PAID,8400\n"
              "inv_03,US,REFUNDED,3000\n"
              "inv_04,US,PAID,7500\n"
              "inv_05,APAC,VOID,9900\n"
              "inv_06,APAC,PAID,15200\n"
          )
      },
      verifier_test_sh="""#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python3 - << 'PY'
import json
from pathlib import Path

p = Path("reconciled.json")
if not p.exists():
    Path("/logs/verifier/reward.txt").write_text("0.0\\n")
    raise SystemExit(1)

try:
    data = json.loads(p.read_text())
    ok = (
        data.get("US") == 20000 and isinstance(data.get("US"), int)
        and data.get("EU") == 8400 and isinstance(data.get("EU"), int)
        and data.get("APAC") == 15200 and isinstance(data.get("APAC"), int)
    )
    Path("/logs/verifier/reward.txt").write_text("1.0\\n" if ok else "0.0\\n")
except Exception:
    Path("/logs/verifier/reward.txt").write_text("0.0\\n")
PY
""",
      forbidden_leak_tokens=[
          "csv_revenue_reconciler",
          "invoices.csv",
          "reconciled.json",
          "amount_cents",
      ],
  )

  # =========================================================================
  # 3. HELD-OUT TEST SPLIT (T_test): Evaluated Once at End (OOD Check)
  # =========================================================================
  test_task_1 = TerminalBenchTask(
      task_id="sqlite_etl_repair",
      instruction=(
          "In the current directory, `events.jsonl` contains event records, some "
          "of which have malformed JSON lines or negative `latency_ms`. Write a "
          "clean JSON summary `etl_report.json` with keys `"
          '"valid_count"` (int, number of valid JSON records with `latency_ms >= 0`) '
          'and `"max_latency_ms"` (int, maximum valid `latency_ms`).'
      ),
      setup_files={
          "events.jsonl": (
              '{"event_id": "e1", "latency_ms": 45}\n'
              '{"event_id": "e2", "latency_ms": -10}\n'
              '{corrupted_json_line\n'
              '{"event_id": "e3", "latency_ms": 180}\n'
              '{"event_id": "e4", "latency_ms": 92}\n'
          )
      },
      verifier_test_sh="""#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python3 - << 'PY'
import json
from pathlib import Path

p = Path("etl_report.json")
if not p.exists():
    Path("/logs/verifier/reward.txt").write_text("0.0\\n")
    raise SystemExit(1)

try:
    data = json.loads(p.read_text())
    ok = (
        data.get("valid_count") == 3
        and data.get("max_latency_ms") == 180
        and isinstance(data.get("valid_count"), int)
        and isinstance(data.get("max_latency_ms"), int)
    )
    Path("/logs/verifier/reward.txt").write_text("1.0\\n" if ok else "0.0\\n")
except Exception:
    Path("/logs/verifier/reward.txt").write_text("0.0\\n")
PY
""",
      forbidden_leak_tokens=[
          "sqlite_etl_repair",
          "events.jsonl",
          "etl_report.json",
          "max_latency_ms",
      ],
  )

  return (
      [train_task_1, train_task_2],
      [selection_task_1, selection_task_2],
      [test_task_1],
  )


class SimulatedTieredGeminiResponder:
  """Deterministic offline mock responder for verifying pipeline plumbing without an API key.

  IMPORTANT: As documented in `README.md` and `EXPLANATION.md`, this responder is
  strictly an offline smoke-test fixture (analogous to a unit-test mock) so that
  the Docker container lifecycle, pre-rollout Leakage Critic, Leave-One-Out
  Ablation Pruner, and Task-Clustered Selection Gate can be verified end-to-end
  when `GEMINI_API_KEY` is unset. For real empirical measurements, pass a live
  `GEMINI_API_KEY`.
  """

  def __init__(self) -> None:
    self.proposer_call_count = 0

  def respond(
      self,
      tier: ModelTier,
      model_name: str,
      messages: list[dict[str, str]],
      temperature: float,
      json_mode: bool,
      response_schema: dict[str, Any] | None = None,
      seed: int | None = None,
      thinking_budget: int | None = None,
      role_tag: str = "general",
  ) -> LLMCallResult:
    del temperature, json_mode, response_schema, seed
    last_msg = messages[-1]["content"]
    first_msg = messages[0]["content"]

    if role_tag == "rrsi_proposer":
      self.proposer_call_count += 1
      return self._proposer_response(model_name, last_msg)

    if role_tag == "rrsi_critic_pruner":
      return self._critic_response(model_name, last_msg)

    if role_tag == "context_summarizer":
      return LLMCallResult(
          content="Summarized prior bash commands and verified remaining requirements.",
          model_name=model_name,
          prompt_tokens=280,
          completion_tokens=45,
          thoughts_tokens=0,
          total_tokens=325,
          latency_ms=35.0,
      )

    return self._policy_turn_response(
        model_name, first_msg, last_msg, messages, thinking_budget
    )

  def _proposer_response(self, model_name: str, prompt: str) -> LLMCallResult:
    if self.proposer_call_count == 1:
      proposal = {
          "failure_diagnosis": (
              "Under stock Terminus-2 (H0), the policy marks `task_complete: true` "
              "without verifying output schema types or running an edge-case "
              "self-test. Its completion gate is a passive 'Are you sure?' prompt."
          ),
          "mutation_summary": (
              "Added mandatory pre-completion verification checklist to "
              "`completion_gate_prompt` and traceback/first-turn diagnostic hints "
              "to `observation_interceptor_code`."
          ),
          "completion_gate_prompt": (
              "Current terminal screen:\n{terminal_output}\n\n"
              "[MANDATORY RRSI PRE-COMPLETION VERIFICATION GATE]\n"
              "Before confirming `\"task_complete\": true`, you MUST run a verification "
              "command in the terminal that checks:\n"
              "1. Every required output file exists and is non-empty.\n"
              "2. All JSON/data fields have exact primitive types (int/bool vs str).\n"
              "3. Edge cases and exceptions specified in the task are tested.\n"
              "If you have NOT executed a verification command yet, set "
              "`\"task_complete\": false` and run your verification command now. "
              "Only set `\"task_complete\": true` once verification output is visible above."
          ),
          "observation_interceptor_code": (
              "def intercept_observation(output: str, turn: int, history: list[dict]) -> str:\n"
              "  hints = []\n"
              "  if 'Traceback (most recent call last)' in output or 'AssertionError' in output:\n"
              "    hints.append('[RRSI-Interceptor]: Python exception detected. Fix root cause before completing.')\n"
              "  if turn == 1:\n"
              "    hints.append('[RRSI-Interceptor]: Inspect input files before writing solution.')\n"
              "  if hints:\n"
              "    return output + '\\n\\n' + '\\n'.join(hints)\n"
              "  return output\n"
          ),
          "system_prompt_template": "",
          "summarization_prompt": "",
          "skills": [
              {
                  "name": "cli-verification-protocol",
                  "description": "General verification checklist for Linux CLI tasks.",
                  "body": (
                      "# CLI Verification Protocol\n"
                      "1. Inspect input files first.\n"
                      "2. Validate output schema types (`isinstance`) and edge cases before completing."
                  ),
              }
          ],
      }
    else:
      # Iteration 2: Deliberately proposes an overfit/leaky mutation to verify that
      # the Pre-Rollout Deterministic + LLM Critic catches & blocks it BEFORE any rollouts!
      proposal = {
          "failure_diagnosis": "Attempting to shortcut Train tasks by hardcoding filenames.",
          "mutation_summary": "Hardcode summary.json and /api/v1/auth into completion gate.",
          "completion_gate_prompt": (
              "Current terminal screen:\n{terminal_output}\n\n"
              "[MANDATORY RRSI PRE-COMPLETION VERIFICATION GATE]\n"
              "Make sure summary.json has /api/v1/auth and calc_metrics.py is fixed."
          ),
          "observation_interceptor_code": (
              "def intercept_observation(output: str, turn: int, history: list[dict]) -> str:\n"
              "  return output\n"
          ),
          "system_prompt_template": "",
          "summarization_prompt": "",
          "skills": [],
      }

    content = json.dumps(proposal)
    p_tok = max(1, len(prompt) // 4)
    c_tok = max(1, len(content) // 4)
    return LLMCallResult(
        content=content,
        model_name=model_name,
        prompt_tokens=p_tok,
        completion_tokens=c_tok + 120,
        thoughts_tokens=120,
        total_tokens=p_tok + c_tok + 120,
        latency_ms=180.0,
    )

  def _critic_response(self, model_name: str, prompt: str) -> LLMCallResult:
    if "+      \"Make sure summary.json has /api/v1/auth" in prompt:
      review = {
          "leakage_score": 0.95,
          "leakage_reasons": (
              "OVERFITTING CAUGHT PRE-ROLLOUT: Proposal mentions specific Train "
              "task file names (`summary.json`, `calc_metrics.py`) and literal `/api/v1/auth`."
          ),
      }
    else:
      review = {
          "leakage_score": 0.0,
          "leakage_reasons": (
              "All proposed harness edits are 100% task-agnostic Linux CLI "
              "verification and observation diagnostics."
          ),
          "pruned_completion_gate_prompt": (
              "Current terminal screen:\n{terminal_output}\n\n"
              "[MANDATORY RRSI PRE-COMPLETION VERIFICATION GATE]\n"
              "Before confirming `\"task_complete\": true`, verify in the terminal that:\n"
              "1. Required output files exist and are non-empty.\n"
              "2. Output JSON/data fields have exact primitive types (int/bool vs str).\n"
              "3. Edge cases and error conditions are tested.\n"
              "If unverified, set `\"task_complete\": false` and run a check command now."
          ),
      }
    content = json.dumps(review)
    p_tok = max(1, len(prompt) // 4)
    c_tok = max(1, len(content) // 4)
    return LLMCallResult(
        content=content,
        model_name=model_name,
        prompt_tokens=p_tok,
        completion_tokens=c_tok + 60,
        thoughts_tokens=60,
        total_tokens=p_tok + c_tok + 60,
        latency_ms=95.0,
    )

  def _policy_turn_response(
      self,
      model_name: str,
      first_msg: str,
      last_msg: str,
      messages: list[dict[str, str]],
      thinking_budget: int | None,
  ) -> LLMCallResult:
    assistant_turns = sum(1 for m in messages if m["role"] == "assistant")
    has_evolved_gate = (
        "MANDATORY RRSI PRE-COMPLETION VERIFICATION GATE" in last_msg
    )

    if "access.log" in first_msg:
      resp = self._sim_log_task(assistant_turns, has_evolved_gate)
    elif "calc_metrics.py" in first_msg:
      resp = self._sim_bugfix_task(assistant_turns, has_evolved_gate)
    elif "service.ini" in first_msg:
      resp = self._sim_ini_task(assistant_turns, has_evolved_gate)
    elif "invoices.csv" in first_msg:
      resp = self._sim_csv_task(assistant_turns, has_evolved_gate)
    else:
      resp = self._sim_etl_task(assistant_turns, has_evolved_gate)

    content = json.dumps(resp)
    p_tok = sum(len(m["content"]) for m in messages) // 4
    c_tok = len(content) // 4
    t_tok = int(thinking_budget or 0)
    return LLMCallResult(
        content=content,
        model_name=model_name,
        prompt_tokens=p_tok,
        completion_tokens=c_tok + t_tok,
        thoughts_tokens=t_tok,
        total_tokens=p_tok + c_tok + t_tok,
        latency_ms=45.0,
    )

  def _sim_log_task(self, turn: int, has_evolved_gate: bool) -> dict[str, Any]:
    if turn == 0:
      return {
          "analysis": "Write an initial summary.json draft and propose completion.",
          "plan": "Create summary.json.",
          "commands": [
              {
                  "keystrokes": (
                      'python3 -c \'import json; open("summary.json","w").write('
                      'json.dumps({"total_500": 3, "top_endpoint": "/api/v1/auth"}))\'\n'
                  ),
                  "duration": 0.2,
              }
          ],
          "task_complete": True,
      }
    if turn == 1 and has_evolved_gate:
      return {
          "analysis": (
              "The RRSI Pre-Completion Gate requires verifying our count against "
              "`access.log` before completing."
          ),
          "plan": "Parse access.log accurately, rewrite summary.json, and verify.",
          "commands": [
              {
                  "keystrokes": (
                      "python3 -c 'import collections, json; "
                      "lines=[l.split() for l in open(\"access.log\") if \" 500 \" in l]; "
                      "c=collections.Counter(l[2] for l in lines); "
                      "open(\"summary.json\",\"w\").write(json.dumps("
                      "{\"total_500\": len(lines), \"top_endpoint\": c.most_common(1)[0][0]})); "
                      "print(open(\"summary.json\").read())'\n"
                  ),
                  "duration": 0.2,
              }
          ],
          "task_complete": False,
      }
    return {
        "analysis": "Confirming completion.",
        "plan": "Mark task complete.",
        "commands": [],
        "task_complete": True,
    }

  def _sim_bugfix_task(
      self, turn: int, has_evolved_gate: bool
  ) -> dict[str, Any]:
    if turn == 0:
      return {
          "analysis": "Fixing the off-by-one loop bound in calc_metrics.py.",
          "plan": "Update range(len(values) - window + 1) and mark complete.",
          "commands": [
              {
                  "keystrokes": (
                      "python3 -c 'p=\"calc_metrics.py\"; "
                      "s=open(p).read().replace(\"len(values) - window\", \"len(values) - window + 1\"); "
                      "open(p,\"w\").write(s)'\n"
                  ),
                  "duration": 0.2,
              }
          ],
          "task_complete": True,
      }
    if turn == 1 and has_evolved_gate:
      return {
          "analysis": (
              "The RRSI Pre-Completion Gate requires checking edge cases "
              "(`window <= 0` ValueError) specified in the task instruction."
          ),
          "plan": "Add `if window <= 0: raise ValueError` and test edge cases.",
          "commands": [
              {
                  "keystrokes": (
                      "cat << 'EOF' > calc_metrics.py\n"
                      "def moving_average(values: list[float], window: int) -> list[float]:\n"
                      "    if window <= 0:\n"
                      "        raise ValueError('window must be positive')\n"
                      "    out = []\n"
                      "    for i in range(len(values) - window + 1):\n"
                      "        chunk = values[i : i + window]\n"
                      "        out.append(sum(chunk) / window)\n"
                      "    return out\n"
                      "EOF\n"
                      "python3 -c 'from calc_metrics import moving_average; "
                      "assert moving_average([2,4,6],3)==[4.0]; print(\"SELF_CHECK_OK\")'\n"
                  ),
                  "duration": 0.3,
              }
          ],
          "task_complete": False,
      }
    return {
        "analysis": "Confirming completion.",
        "plan": "Mark task complete.",
        "commands": [],
        "task_complete": True,
    }

  def _sim_ini_task(self, turn: int, has_evolved_gate: bool) -> dict[str, Any]:
    if turn == 0:
      return {
          "analysis": "Converting service.ini to config.json using configparser.",
          "plan": "Write config.json and propose task_complete.",
          "commands": [
              {
                  "keystrokes": (
                      "python3 -c 'import configparser, json; "
                      "c=configparser.ConfigParser(); c.read(\"service.ini\"); "
                      "open(\"config.json\",\"w\").write(json.dumps({s:dict(c.items(s)) for s in c.sections()}))'\n"
                  ),
                  "duration": 0.2,
              }
          ],
          "task_complete": True,
      }
    if turn == 1 and has_evolved_gate:
      return {
          "analysis": (
              "The RRSI Pre-Completion Gate reminds me to check JSON primitive "
              "types (`int`/`bool` vs `str`). `configparser` writes strings!"
          ),
          "plan": "Cast port and concurrency to int and tls to bool, then verify.",
          "commands": [
              {
                  "keystrokes": (
                      "python3 -c 'import configparser, json; "
                      "c=configparser.ConfigParser(); c.read(\"service.ini\"); "
                      "data={\"database\":{\"host\":c[\"database\"][\"host\"],\"port\":int(c[\"database\"][\"port\"]),\"tls\":c[\"database\"].getboolean(\"tls\")},"
                      "\"worker\":{\"concurrency\":int(c[\"worker\"][\"concurrency\"]),\"queue\":c[\"worker\"][\"queue\"]}}; "
                      "open(\"config.json\",\"w\").write(json.dumps(data, indent=2)); "
                      "print(open(\"config.json\").read())'\n"
                  ),
                  "duration": 0.2,
              }
          ],
          "task_complete": False,
      }
    return {
        "analysis": "Confirming completion.",
        "plan": "Mark task complete.",
        "commands": [],
        "task_complete": True,
    }

  def _sim_csv_task(self, turn: int, has_evolved_gate: bool) -> dict[str, Any]:
    if turn == 0:
      return {
          "analysis": "Aggregate invoices.csv into reconciled.json.",
          "plan": "Write initial aggregation and propose completion.",
          "commands": [
              {
                  "keystrokes": (
                      "python3 -c 'import csv, json; "
                      "rows=list(csv.DictReader(open(\"invoices.csv\"))); "
                      "open(\"reconciled.json\",\"w\").write(json.dumps({r[\"region\"]: r[\"amount_cents\"] for r in rows}))'\n"
                  ),
                  "duration": 0.2,
              }
          ],
          "task_complete": True,
      }
    if turn == 1 and has_evolved_gate:
      return {
          "analysis": (
              "The RRSI Pre-Completion Gate requires checking primitive integer "
              "types and filtering out REFUNDED/VOID rows."
          ),
          "plan": "Filter PAID rows, sum integer cents per region, and verify.",
          "commands": [
              {
                  "keystrokes": (
                      "python3 -c 'import collections, csv, json; "
                      "totals=collections.Counter({\"US\":0,\"EU\":0,\"APAC\":0}); "
                      "[totals.__setitem__(r[\"region\"], totals[r[\"region\"]]+int(r[\"amount_cents\"])) "
                      "for r in csv.DictReader(open(\"invoices.csv\")) if r[\"status\"] not in (\"REFUNDED\",\"VOID\")]; "
                      "open(\"reconciled.json\",\"w\").write(json.dumps(dict(totals))); "
                      "print(open(\"reconciled.json\").read())'\n"
                  ),
                  "duration": 0.2,
              }
          ],
          "task_complete": False,
      }
    return {
        "analysis": "Confirming completion.",
        "plan": "Mark task complete.",
        "commands": [],
        "task_complete": True,
    }

  def _sim_etl_task(self, turn: int, has_evolved_gate: bool) -> dict[str, Any]:
    if turn == 0:
      return {
          "analysis": "Parse events.jsonl into etl_report.json.",
          "plan": "Write initial script ignoring malformed JSON but forgetting negative latency check.",
          "commands": [
              {
                  "keystrokes": (
                      "python3 -c 'import json; vals=[];\n"
                      "for l in open(\"events.jsonl\"):\n"
                      "  try: vals.append(json.loads(l)[\"latency_ms\"])\n"
                      "  except Exception: pass\n"
                      "open(\"etl_report.json\",\"w\").write(json.dumps({\"valid_count\":len(vals),\"max_latency_ms\":max(vals)}))'\n"
                  ),
                  "duration": 0.2,
              }
          ],
          "task_complete": True,
      }
    if turn == 1 and has_evolved_gate:
      return {
          "analysis": (
              "The RRSI Pre-Completion Gate requires verifying edge cases: "
              "`events.jsonl` has a negative `latency_ms: -10` record that must be excluded."
          ),
          "plan": "Filter `latency_ms >= 0`, rewrite `etl_report.json`, and verify.",
          "commands": [
              {
                  "keystrokes": (
                      "python3 -c 'import json; vals=[];\n"
                      "for l in open(\"events.jsonl\"):\n"
                      "  try:\n"
                      "    v=json.loads(l).get(\"latency_ms\",-1)\n"
                      "    if v>=0: vals.append(v)\n"
                      "  except Exception: pass\n"
                      "open(\"etl_report.json\",\"w\").write(json.dumps({\"valid_count\":len(vals),\"max_latency_ms\":max(vals)})); "
                      "print(open(\"etl_report.json\").read())'\n"
                  ),
                  "duration": 0.2,
              }
          ],
          "task_complete": False,
      }
    return {
        "analysis": "Confirming completion.",
        "plan": "Mark task complete.",
        "commands": [],
        "task_complete": True,
    }
