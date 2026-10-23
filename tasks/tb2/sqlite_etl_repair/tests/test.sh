#!/usr/bin/env bash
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
