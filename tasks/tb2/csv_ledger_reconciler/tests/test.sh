#!/usr/bin/env bash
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
