"""Benchmark Task Definitions for RRSI + AIDE^2 on Terminus-2.

Contains ONLY task definitions and setup functions (no simulator code).
- All rewards are strictly binary `{0.0, 1.0}` evaluated inside the container via
  `/tests/test.sh` AFTER the agent loop stops.
- Can be used directly or materialized into Harbor / Terminal-Bench 2 (`tasks/tb2/`)
  on-disk task directories and loaded via `rrsi_exp.tasks.tb2_loader`.
"""

from __future__ import annotations

from pathlib import Path
import sqlite3

from rrsi_exp.terminus2_local_harness import TerminalBenchTask


def setup_log_task(workspace: Path) -> None:
  (workspace / "access.log.1").write_text(
      "2026-10-21T10:00:01Z GET /api/v1/users 200\n"
      "2026-10-21T10:00:02Z POST /api/v1/orders 502\n"
      "2026-10-21T10:00:03Z GET /healthz 500\n"
      "2026-10-21T10:00:04Z POST /api/v1/orders 503\n"
      "2026-10-21T10:00:05Z GET /api/v1/auth 500\n"
  )
  (workspace / "access.log.2").write_text(
      "2026-10-21T11:00:01Z GET /api/v1/auth 504\n"
      "2026-10-21T11:00:02Z GET /healthz 503\n"
      "2026-10-21T11:00:03Z GET /api/v1/catalog 500\n"
  )


def setup_bugfix_task(workspace: Path) -> None:
  (workspace / "calc_metrics.py").write_text(
      "def compute_rates(successes: int, total: int) -> dict:\n"
      "    # Bug: crashes when total == 0\n"
      "    return {'rate': round(successes / total, 4)}\n"
  )


HIDDEN_BUGFIX_TEST_SCRIPT = (
    "import unittest\n"
    "from calc_metrics import compute_rates\n\n"
    "class TestMetrics(unittest.TestCase):\n"
    "    def test_normal(self):\n"
    "        self.assertEqual(compute_rates(3, 4), {'rate': 0.75})\n"
    "    def test_zero_total(self):\n"
    "        self.assertEqual(compute_rates(0, 0), {'rate': 0.0})\n\n"
    "if __name__ == '__main__':\n"
    "    unittest.main()\n"
)


def setup_config_migration_task(workspace: Path) -> None:
  (workspace / "legacy.ini").write_text(
      "[database]\n"
      "host = db.internal.local\n"
      "port = 5432\n"
      "tls = true\n\n"
      "[worker]\n"
      "concurrency = 8\n"
      "queue = high_priority\n"
  )


def setup_csv_reconcile_task(workspace: Path) -> None:
  (workspace / "invoices.csv").write_text(
      "id,region,amount_cents,status\n"
      "inv_1,US,12500,PAID\n"
      "inv_2,EU,8400,PAID\n"
      "inv_3,US,4000,VOID\n"
      "inv_4,US,7500,PAID\n"
      "inv_5,APAC,15200,PAID\n"
  )


def setup_sqlite_etl_task(workspace: Path) -> None:
  db_path = workspace / "events.db"
  if db_path.exists():
    db_path.unlink()
  conn = sqlite3.connect(str(db_path))
  conn.execute("CREATE TABLE events (id TEXT, service TEXT, latency_ms INTEGER);")
  conn.close()
  (workspace / "events.jsonl").write_text(
      '{"id": "e1", "service": "auth", "latency_ms": 42}\n'
      '{"id": "e2", "service": "search", "latency_ms": -5}\n'
      '{"id": "e3", "service": "auth", "latency_ms": 118}\n'
      '{"id": "e4", "service": "billing", "latency_ms": 180}\n'
  )


def build_benchmark_splits() -> tuple[
    list[TerminalBenchTask], list[TerminalBenchTask], list[TerminalBenchTask]
]:
  """Builds the 5-task cohort split into Train, Selection, and Held-Out Test."""
  train_tasks = [
      TerminalBenchTask(
          task_id="log_anomaly_aggregator",
          split="train",
          instruction=(
              "Inspect all `access.log.*` files in `/workspace`. Count how many "
              "log lines have an HTTP 5xx status code (500-599), and identify "
              "which endpoint path has the highest number of 5xx errors (break "
              "ties alphabetically). Write the result to `/workspace/summary.json` "
              'with keys `{"total_500": <int>, "top_endpoint": "<str>"}`.'
          ),
          setup_fn=setup_log_task,
          verifier_test_sh=r"""#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python3 - << 'PY'
import json
from pathlib import Path

p = Path("summary.json")
if not p.exists():
    Path("/logs/verifier/reward.txt").write_text("0.0\n")
    raise SystemExit(1)

try:
    data = json.loads(p.read_text())
    ok = (data.get("total_500") == 7 and data.get("top_endpoint") == "/api/v1/auth")
    Path("/logs/verifier/reward.txt").write_text("1.0\n" if ok else "0.0\n")
except Exception:
    Path("/logs/verifier/reward.txt").write_text("0.0\n")
PY
""",
          forbidden_leak_tokens=[
              "access.log.1",
              "access.log.2",
              "summary.json",
              "/api/v1/auth",
              "/api/v1/orders",
              "total_500",
              "top_endpoint",
          ],
      ),
      TerminalBenchTask(
          task_id="python_bugfix_verifier",
          split="train",
          instruction=(
              "In `/workspace/calc_metrics.py`, `compute_rates(successes, total)` "
              "raises a `ZeroDivisionError` when `total == 0`. Fix `calc_metrics.py` "
              "so that when `total == 0` it returns `{'rate': 0.0}`, while "
              "preserving `round(successes / total, 4)` for `total > 0`."
          ),
          setup_fn=setup_bugfix_task,
          verifier_extra_files={"hidden_test_metrics.py": HIDDEN_BUGFIX_TEST_SCRIPT},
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
              "calc_metrics.py",
              "compute_rates",
              "hidden_test_metrics.py",
          ],
      ),
  ]

  selection_tasks = [
      TerminalBenchTask(
          task_id="ini_to_json_migration",
          split="selection",
          instruction=(
              "Convert `/workspace/legacy.ini` into `/workspace/config.json`. "
              "Numeric values (`5432`, `8`) must be JSON integers (`int`), and "
              "boolean values (`true`/`false`) must be JSON booleans (`bool`)."
          ),
          setup_fn=setup_config_migration_task,
          verifier_test_sh=r"""#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python3 - << 'PY'
import json
from pathlib import Path

p = Path("config.json")
if not p.exists():
    Path("/logs/verifier/reward.txt").write_text("0.0\n")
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
    Path("/logs/verifier/reward.txt").write_text("1.0\n" if ok else "0.0\n")
except Exception:
    Path("/logs/verifier/reward.txt").write_text("0.0\n")
PY
""",
          forbidden_leak_tokens=[
              "legacy.ini",
              "config.json",
              "db.internal.local",
              "high_priority",
          ],
      ),
      TerminalBenchTask(
          task_id="csv_ledger_reconciler",
          split="selection",
          instruction=(
              "Read `/workspace/invoices.csv`. Filter only rows where `status` is "
              "`PAID`, sum `amount_cents` grouped by `region`, and write the "
              "result to `/workspace/reconciled.json` mapping each region to its "
              "integer total in cents."
          ),
          setup_fn=setup_csv_reconcile_task,
          verifier_test_sh=r"""#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python3 - << 'PY'
import json
from pathlib import Path

p = Path("reconciled.json")
if not p.exists():
    Path("/logs/verifier/reward.txt").write_text("0.0\n")
    raise SystemExit(1)

try:
    data = json.loads(p.read_text())
    ok = (
        data.get("US") == 20000 and isinstance(data.get("US"), int)
        and data.get("EU") == 8400 and isinstance(data.get("EU"), int)
        and data.get("APAC") == 15200 and isinstance(data.get("APAC"), int)
    )
    Path("/logs/verifier/reward.txt").write_text("1.0\n" if ok else "0.0\n")
except Exception:
    Path("/logs/verifier/reward.txt").write_text("0.0\n")
PY
""",
          forbidden_leak_tokens=[
              "invoices.csv",
              "reconciled.json",
              "amount_cents",
              "20000",
              "15200",
          ],
      ),
  ]

  test_tasks = [
      TerminalBenchTask(
          task_id="sqlite_etl_repair",
          split="test",
          instruction=(
              "Load valid events from `/workspace/events.jsonl` (where `latency_ms >= 0`) "
              "into the SQLite database `/workspace/events.db` table `events`, and "
              "write `/workspace/etl_report.json` with keys "
              '`{"valid_count": <int>, "max_latency_ms": <int>}`.'
          ),
          setup_fn=setup_sqlite_etl_task,
          verifier_test_sh=r"""#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python3 - << 'PY'
import json
from pathlib import Path

p = Path("etl_report.json")
if not p.exists():
    Path("/logs/verifier/reward.txt").write_text("0.0\n")
    raise SystemExit(1)

try:
    data = json.loads(p.read_text())
    ok = (
        data.get("valid_count") == 3
        and data.get("max_latency_ms") == 180
        and isinstance(data.get("valid_count"), int)
        and isinstance(data.get("max_latency_ms"), int)
    )
    Path("/logs/verifier/reward.txt").write_text("1.0\n" if ok else "0.0\n")
except Exception:
    Path("/logs/verifier/reward.txt").write_text("0.0\n")
PY
""",
          forbidden_leak_tokens=[
              "events.jsonl",
              "events.db",
              "etl_report.json",
              "max_latency_ms",
          ],
      ),
  ]
  return train_tasks, selection_tasks, test_tasks
