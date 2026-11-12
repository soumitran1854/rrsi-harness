#!/usr/bin/env bash
set -euo pipefail
python3 -c '
import json
data = json.load(open("summary.json"))
assert data == {"total_500": 4, "top_endpoint": "/api/v1/auth"}, f"Mismatch: {data}"
'
