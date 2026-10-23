#!/usr/bin/env bash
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
