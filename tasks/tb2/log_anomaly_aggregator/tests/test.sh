#!/usr/bin/env bash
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
