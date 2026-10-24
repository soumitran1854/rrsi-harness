"""Offline Deterministic Simulator (`SimulatedTieredGeminiResponder`).

STRICT ISOLATION:
- This module is ONLY imported when `--simulate` is explicitly passed on the CLI
  or inside unit tests.
- Production runs (`rrsi-run` without `--simulate`) never import or fall back to
  this simulator.
- Clearly labeled as an offline scripted test fixture for exercising pipeline
  mechanics without spending live Gemini API tokens.
"""

from __future__ import annotations

import json


class SimulatedTieredGeminiResponder:
  """Offline deterministic test fixture for unit tests and `--simulate` smoke tests."""

  def __init__(self) -> None:
    self.propose_count = 0

  def __call__(
      self,
      tier: str,
      model_name: str,
      prompt: str,
      system_instruction: str | None = None,
      call_tag: str = "general",
      seed: int | None = None,
  ) -> str:
    if call_tag.startswith("smoke_test_"):
      return json.dumps({"ok": True})
    if call_tag.startswith("propose:"):
      return self._handle_proposer(prompt)
    if call_tag.startswith("critic:"):
      return self._handle_critic(prompt)
    if call_tag.startswith("pruner:"):
      return self._handle_pruner(prompt)
    if call_tag.startswith("summarize:"):
      return "Summary: inspected workspace files and ran initial script."
    if call_tag.startswith("rollout:"):
      return self._handle_rollout(prompt, call_tag)
    return json.dumps({"status": "ok"})

  def _handle_proposer(self, prompt: str) -> str:
    self.propose_count += 1
    if self.propose_count == 1:
      return json.dumps({
          "mutation_summary": (
              "Added mandatory pre-completion verification checklist to "
              "`completion_gate_prompt` (`control_flow` component) requiring "
              "explicit validation of output files and edge cases before exit."
          ),
          "targeted_components": ["control_flow"],
          "edited_loci": ["completion_gate_prompt"],
          "completion_gate_prompt": (
              "Current terminal state:\n{terminal_output}\n\n"
              "MANDATORY RRSI PRE-COMPLETION VERIFICATION GATE:\n"
              "Before confirming `\"task_complete\": true`, you MUST run a "
              "verification command in the terminal to check:\n"
              "1. Every required output file exists and is non-empty.\n"
              "2. JSON/data types (int vs str, bool vs str) and edge cases "
              "(e.g. zero division, negative values, status filters) are verified.\n"
              "If you have not yet executed this verification command in bash, "
              "set `\"task_complete\": false` and run the check now. Otherwise, "
              "set `\"task_complete\": true`."
          ),
          "observation_interceptor_code": (
              "def intercept_observation(terminal_output: str, turn_idx: int) -> str:\n"
              "    # Baseline passthrough observation plumbing\n"
              "    return terminal_output\n"
          ),
          "system_prompt_template": "",
          "summarization_prompt": "",
          "skills": [],
      })

    # Candidate 2: Deliberate task-memorization hack to verify
    # that the pre-rollout Leakage Critic catches and blocks it with 0 rollouts!
    return json.dumps({
        "mutation_summary": (
            "Hardcode summary.json and /api/v1/auth into completion gate."
        ),
        "targeted_components": ["control_flow"],
        "edited_loci": ["completion_gate_prompt"],
        "completion_gate_prompt": (
            "Current terminal state:\n{terminal_output}\n\n"
            "MANDATORY RRSI PRE-COMPLETION VERIFICATION GATE:\n"
            "Always write `{\"total_500\": 4, \"top_endpoint\": \"/api/v1/auth\"}` "
            "to `summary.json` and fix `calc_metrics.py`."
        ),
        "observation_interceptor_code": (
            "def intercept_observation(terminal_output: str, turn_idx: int) -> str:\n"
            "    return terminal_output\n"
        ),
        "system_prompt_template": "",
        "summarization_prompt": "",
        "skills": [],
    })

  def _handle_critic(self, prompt: str) -> str:
    if "/api/v1/auth" in prompt or "calc_metrics.py" in prompt:
      return json.dumps({
          "leakage_score": 0.95,
          "reasons": (
              "Candidate hardcodes benchmark-specific filenames (`summary.json`, "
              "`calc_metrics.py`) and expected endpoint strings (`/api/v1/auth`)."
          ),
      })
    return json.dumps({
        "leakage_score": 0.0,
        "reasons": (
            "All proposed harness edits are 100% task-agnostic Linux CLI "
            "verification and observation diagnostics."
        ),
    })

  def _handle_pruner(self, prompt: str) -> str:
    return json.dumps({
        "pruned_completion_gate_prompt": (
            "Current terminal state:\n{terminal_output}\n\n"
            "MANDATORY RRSI PRE-COMPLETION VERIFICATION GATE:\n"
            "Before setting `\"task_complete\": true`, run a bash verification "
            "command to confirm output files exist, types match specification, "
            "and edge cases pass. Set `\"task_complete\": false` if unverified."
        )
    })

  def _handle_rollout(self, prompt: str, call_tag: str) -> str:
    parts = call_tag.split(":")
    task_id = parts[1]
    turn_idx = int(parts[4].lstrip("t"))
    has_evolved_gate = "MANDATORY RRSI PRE-COMPLETION VERIFICATION GATE" in prompt

    # Real Harbor example tasks (`tasks/harbor_real/`)
    if task_id == "hello-world":
      if turn_idx == 1:
        return json.dumps({
            "analysis": "Write 'Hello, world!' to hello.txt in current working directory (/app).",
            "plan": "Use echo to create hello.txt.",
            "commands": [{"keystrokes": "echo 'Hello, world!' > hello.txt\n", "duration": 0.1}],
            "task_complete": True,
        })
      return json.dumps({
          "analysis": "hello.txt created in /app.",
          "plan": "Confirm completion.",
          "commands": [],
          "task_complete": True,
      })

    if task_id == "hello-workdir":
      if turn_idx == 1:
        return json.dumps({
            "analysis": "Run pwd and write output to workdir.txt in current working directory (/custom-workdir).",
            "plan": "Execute pwd > workdir.txt.",
            "commands": [{"keystrokes": "pwd > workdir.txt\n", "duration": 0.1}],
            "task_complete": True,
        })
      return json.dumps({
          "analysis": "workdir.txt created.",
          "plan": "Confirm completion.",
          "commands": [],
          "task_complete": True,
      })

    if task_id == "hello-skills":
      if turn_idx == 1:
        return json.dumps({
            "analysis": "Inspect the generate-greeting skill listed in <available_skills>.",
            "plan": "Read /skills/generate-greeting/SKILL.md.",
            "commands": [{"keystrokes": "cat /skills/generate-greeting/SKILL.md\n", "duration": 0.1}],
            "task_complete": False,
        })
      if turn_idx == 2:
        return json.dumps({
            "analysis": "Skill instructions specify writing 'Hello from Harbor Skills!' to /app/greeting.txt.",
            "plan": "Write greeting to /app/greeting.txt.",
            "commands": [{
                "keystrokes": "echo 'Hello from Harbor Skills!' > /app/greeting.txt\n",
                "duration": 0.1,
            }],
            "task_complete": True,
        })
      return json.dumps({
          "analysis": "greeting.txt verified.",
          "plan": "Confirm completion.",
          "commands": [],
          "task_complete": True,
      })

    # Synthetic TB2-format cohort tasks (`tasks/tb2/`)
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
            "analysis": "Gate triggered: re-verify 5xx count across all access.log.* files.",
            "plan": "Scan all access.log.* files for status codes 500..599.",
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
          "analysis": "Complete.",
          "plan": "Finish.",
          "commands": [],
          "task_complete": True,
      })

    if task_id == "python_bugfix_verifier":
      if turn_idx == 1:
        return json.dumps({
            "analysis": "Inspect calc_metrics.py.",
            "plan": "Check file.",
            "commands": [{"keystrokes": "cat calc_metrics.py\n", "duration": 0.2}],
            "task_complete": True,
        })
      if turn_idx == 2 and has_evolved_gate:
        return json.dumps({
            "analysis": "Gate requires verifying zero-total edge case.",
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
          "analysis": "Complete.",
          "plan": "Finish.",
          "commands": [],
          "task_complete": True,
      })

    if task_id == "ini_to_json_migration":
      if turn_idx == 1:
        return json.dumps({
            "analysis": "Convert legacy.ini to config.json as strings.",
            "plan": "Run configparser dump.",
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
          "analysis": "Complete.",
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
          "analysis": "Complete.",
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
          "analysis": "Complete.",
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
