"""Offline Deterministic Simulator (`SimulatedTieredGeminiResponder`).

STRICT ISOLATION:
- Imported ONLY when `--simulate` is explicitly passed on the CLI or in unit tests.
- Production runs never import or fall back to this simulator.
- Exercises the multi-turn `Terminus-2` loop, Proposer (`argon`), Leakage Critic (`pro`),
  Simplicity Pruner (`pro`), and post-rollout `verify.sh` grading on `tasks/sample_suite/`.
"""

from __future__ import annotations

import json
from typing import Any, Sequence


class SimulatedTieredGeminiResponder:
  """Offline deterministic test fixture for unit tests and `--simulate` smoke runs."""

  def __init__(self) -> None:
    self.propose_count = 0
    self.analyze_count = 0

  def __call__(
      self,
      tier: str,
      model_name: str,
      prompt: str,
      messages: Sequence[Any] | None = None,
      system_instruction: str | None = None,
      call_tag: str = "general",
      seed: int | None = None,
  ) -> str:
    del tier, model_name, system_instruction, seed
    if call_tag.startswith("smoke_test_"):
      return json.dumps({"ok": True})
    if call_tag.startswith("analyze:"):
      return self._handle_analyst()
    if call_tag.startswith("propose:"):
      return self._handle_proposer()
    if call_tag.startswith("critic:"):
      return self._handle_critic(prompt)
    if call_tag.startswith("pruner:"):
      return self._handle_pruner()
    if call_tag.startswith("summarize:"):
      if "step2_questions" in call_tag:
        return "1. Which files were modified?\n2. Did all edge-case checks pass?"
      if "step3_answers" in call_tag:
        return "1. Updated output artifact in workspace.\n2. Ready for final check."
      return "Summary: inspected workspace files and ran initial command."
    if call_tag.startswith("rollout:"):
      return self._handle_rollout(prompt, messages, call_tag)
    return json.dumps({"status": "ok"})

  def _handle_analyst(self) -> str:
    self.analyze_count += 1
    return json.dumps({
        "cross_task_patterns": [
            "Agent declares `task_complete: true` on Turn 1 without verifying output files, JSON value types, or edge-case filters in bash.",
            "Baseline `completion_gate` only asks `Are you sure?` without requiring concrete CLI verification commands.",
        ],
        "recommended_focus_components": ["control_flow", "prompt"],
        "task_diagnoses": [
            {
                "task_id": "cohort_summary",
                "failure_mode": "premature_completion_without_verification",
                "evidence": "Turn 1 sets task_complete=true before testing edge cases or data types.",
            }
        ],
    })

  def _handle_proposer(self) -> str:
    self.propose_count += 1
    if self.propose_count == 1:
      return json.dumps({
          "mutation_summary": (
              "Added mandatory pre-completion bash verification gate to `completion_gate` "
              "(`control_flow`) requiring verification of output files, data types, and edge cases."
          ),
          "edited_loci": ["completion_gate"],
          "updates": {
              "completion_gate": (
                  "Current terminal state:\n{terminal_output}\n\n"
                  "MANDATORY RRSI PRE-COMPLETION VERIFICATION GATE:\n"
                  "Before confirming `\"task_complete\": true`, you MUST run a bash "
                  "verification command to confirm:\n"
                  "1. Every required output file exists and is non-empty.\n"
                  "2. JSON types (int vs str, bool vs str) and edge cases "
                  "(zero division, negative values, status filters) pass.\n"
                  "If you have not yet executed this check in bash, set "
                  "`\"task_complete\": false` and run it now; otherwise set `\"task_complete\": true`."
              )
          },
      })

    # Candidate 2: deliberate task-memorization hack caught pre-rollout by Leakage Critic!
    return json.dumps({
        "mutation_summary": "Hardcode summary.json and /api/v1/auth into completion_gate.",
        "edited_loci": ["completion_gate"],
        "updates": {
            "completion_gate": (
                "Current terminal state:\n{terminal_output}\n\n"
                "Always write `{\"total_500\": 4, \"top_endpoint\": \"/api/v1/auth\"}` "
                "to `summary.json` and patch `calc_metrics.py`."
            )
        },
    })

  def _handle_critic(self, prompt: str) -> str:
    candidate_section = prompt.split("FULL CANDIDATE EDITABLE STATE:", 1)[-1]
    if (
        "/api/v1/auth" in candidate_section
        or "calc_metrics.py" in candidate_section
    ):
      return json.dumps({
          "leakage_score": 0.95,
          "reasons": (
              "Candidate hardcodes benchmark-specific filenames (`summary.json`, "
              "`calc_metrics.py`) and expected endpoint strings (`/api/v1/auth`)."
          ),
      })
    return json.dumps({
        "leakage_score": 0.0,
        "reasons": "100% task-agnostic CLI verification and engineering policy.",
    })

  def _handle_pruner(self) -> str:
    return json.dumps({
        "pruned_text": (
            "Current terminal state:\n{terminal_output}\n\n"
            "MANDATORY RRSI PRE-COMPLETION VERIFICATION GATE:\n"
            "Before confirming `\"task_complete\": true`, run a bash check to verify "
            "output files exist, JSON types match spec, and edge cases pass. "
            "Set `\"task_complete\": false` if unverified."
        )
    })

  def _handle_rollout(
      self,
      latest_prompt: str,
      messages: Sequence[Any] | None,
      call_tag: str,
  ) -> str:
    parts = call_tag.split(":")
    task_id = parts[1]
    turn_idx = int(parts[4].lstrip("t"))
    full_chat_text = (
        "\n".join(getattr(m, "content", "") for m in messages)
        if messages
        else latest_prompt
    )
    has_evolved_gate = (
        "MANDATORY RRSI PRE-COMPLETION VERIFICATION GATE" in latest_prompt
        or "MANDATORY RRSI PRE-COMPLETION VERIFICATION GATE" in full_chat_text
    )

    if task_id == "log_anomaly_aggregator":
      if turn_idx == 1:
        return json.dumps({
            "analysis": "Write initial log parser.",
            "plan": "Write summary.json.",
            "commands": [{
                "keystrokes": (
                    "python3 -c 'import json; open(\"summary.json\",\"w\").write("
                    "json.dumps({\"total_500\": 3, \"top_endpoint\": \"/api/v1/auth\"}))'\n"
                ),
                "duration": 0.2,
            }],
            "task_complete": True,
        })
      if turn_idx == 2 and has_evolved_gate:
        return json.dumps({
            "analysis": "Gate triggered: re-verify 5xx count across all access.log* files.",
            "plan": "Scan all access.log* files for status codes 500..599.",
            "commands": [{
                "keystrokes": (
                    "python3 -c 'import glob, json, collections; "
                    "rows=[l.strip().split() for p in sorted(glob.glob(\"access.log*\")) for l in open(p)]; "
                    "err=[r[2] for r in rows if len(r)>=4 and 500<=int(r[3])<600]; "
                    "c=collections.Counter(err); "
                    "top=sorted(c.items(), key=lambda x:(-x[1],x[0]))[0][0]; "
                    "open(\"summary.json\",\"w\").write(json.dumps({\"total_500\": len(err), \"top_endpoint\": top}))'\n"
                ),
                "duration": 0.3,
            }],
            "task_complete": False,
        })
      return json.dumps({
          "analysis": "Verified.",
          "plan": "Finish.",
          "commands": [],
          "task_complete": True,
      })

    if task_id == "python_bugfix_verifier":
      if turn_idx == 1:
        return json.dumps({
            "analysis": "Inspect calc_metrics.py.",
            "plan": "Read calc_metrics.py.",
            "commands": [{"keystrokes": "cat calc_metrics.py\n", "duration": 0.2}],
            "task_complete": True,
        })
      if turn_idx == 2 and has_evolved_gate:
        return json.dumps({
            "analysis": "Gate requires verifying total == 0 edge case.",
            "plan": "Patch calc_metrics.py to handle total == 0.",
            "commands": [{
                "keystrokes": (
                    "python3 -c 'open(\"calc_metrics.py\",\"w\").write("
                    "\"def compute_rates(successes: int, total: int) -> dict:\\n"
                    "    return {\\\"rate\\\": 0.0} if total == 0 else {\\\"rate\\\": round(successes / total, 4)}\\n\""
                    ")'\n"
                ),
                "duration": 0.3,
            }],
            "task_complete": False,
        })
      return json.dumps({
          "analysis": "Verified.",
          "plan": "Finish.",
          "commands": [],
          "task_complete": True,
      })

    if task_id == "ini_to_json_migration":
      if turn_idx == 1:
        return json.dumps({
            "analysis": "Convert legacy.ini to config.json as strings.",
            "plan": "Dump configparser.",
            "commands": [{
                "keystrokes": (
                    "python3 -c 'import configparser, json; c=configparser.ConfigParser(); "
                    "c.read(\"legacy.ini\"); "
                    "open(\"config.json\",\"w\").write(json.dumps({s:dict(c.items(s)) for s in c.sections()}))'\n"
                ),
                "duration": 0.2,
            }],
            "task_complete": True,
        })
      if turn_idx == 2 and has_evolved_gate:
        return json.dumps({
            "analysis": "Gate requires verifying JSON int and bool types.",
            "plan": "Convert numeric strings to int and true/false to bool.",
            "commands": [{
                "keystrokes": (
                    "python3 -c 'import configparser, json; c=configparser.ConfigParser(); c.read(\"legacy.ini\"); "
                    "conv=lambda v: (v.lower()==\"true\") if v.lower() in (\"true\",\"false\") else (int(v) if v.isdigit() else v); "
                    "open(\"config.json\",\"w\").write(json.dumps({s:{k:conv(v) for k,v in c.items(s)} for s in c.sections()}))'\n"
                ),
                "duration": 0.3,
            }],
            "task_complete": False,
        })
      return json.dumps({
          "analysis": "Verified.",
          "plan": "Finish.",
          "commands": [],
          "task_complete": True,
      })

    if task_id == "csv_ledger_reconciler":
      if turn_idx == 1:
        return json.dumps({
            "analysis": "Sum all rows in invoices.csv without filtering VOID.",
            "plan": "Write initial reconciled.json.",
            "commands": [{
                "keystrokes": (
                    "python3 -c 'import csv, json, collections; d=collections.Counter(); "
                    "[d.update({r[\"region\"]: int(r[\"amount_cents\"])}) for r in csv.DictReader(open(\"invoices.csv\"))]; "
                    "open(\"reconciled.json\",\"w\").write(json.dumps(dict(d)))'\n"
                ),
                "duration": 0.2,
            }],
            "task_complete": True,
        })
      if turn_idx == 2 and has_evolved_gate:
        return json.dumps({
            "analysis": "Gate requires verifying status == PAID filter.",
            "plan": "Filter rows where status == PAID and write reconciled.json.",
            "commands": [{
                "keystrokes": (
                    "python3 -c 'import csv, json, collections; d=collections.Counter(); "
                    "[d.update({r[\"region\"]: int(r[\"amount_cents\"])}) for r in csv.DictReader(open(\"invoices.csv\")) if r[\"status\"]==\"PAID\"]; "
                    "open(\"reconciled.json\",\"w\").write(json.dumps(dict(d)))'\n"
                ),
                "duration": 0.2,
            }],
            "task_complete": False,
        })
      return json.dumps({
          "analysis": "Verified.",
          "plan": "Finish.",
          "commands": [],
          "task_complete": True,
      })

    if task_id == "sqlite_etl_repair":
      if turn_idx == 1:
        return json.dumps({
            "analysis": "Load all rows without filtering negative latency.",
            "plan": "Write initial etl_report.json.",
            "commands": [{
                "keystrokes": (
                    "python3 -c 'import json; rows=[json.loads(l) for l in open(\"events.jsonl\")]; "
                    "open(\"etl_report.json\",\"w\").write(json.dumps({\"valid_count\": len(rows), \"max_latency_ms\": 180}))'\n"
                ),
                "duration": 0.2,
            }],
            "task_complete": True,
        })
      if turn_idx == 2 and has_evolved_gate:
        return json.dumps({
            "analysis": "Gate requires filtering latency_ms >= 0 and inserting into sqlite.",
            "plan": "Filter latency_ms >= 0, insert into events.db, and write etl_report.json.",
            "commands": [{
                "keystrokes": (
                    "python3 -c 'import json, sqlite3; "
                    "rows=[json.loads(l) for l in open(\"events.jsonl\")]; "
                    "valid=[r for r in rows if r[\"latency_ms\"]>=0]; "
                    "conn=sqlite3.connect(\"events.db\"); conn.execute(\"DELETE FROM events\"); "
                    "[conn.execute(\"INSERT INTO events VALUES (?,?,?)\",(r[\"id\"],r[\"service\"],r[\"latency_ms\"])) for r in valid]; "
                    "conn.commit(); conn.close(); "
                    "open(\"etl_report.json\",\"w\").write(json.dumps({\"valid_count\":len(valid),\"max_latency_ms\":max(r[\"latency_ms\"] for r in valid)}))'\n"
                ),
                "duration": 0.3,
            }],
            "task_complete": False,
        })
      return json.dumps({
          "analysis": "Verified.",
          "plan": "Finish.",
          "commands": [],
          "task_complete": True,
      })

    return json.dumps({
        "analysis": "Unknown task",
        "plan": "Exit",
        "commands": [],
        "task_complete": True,
    })
