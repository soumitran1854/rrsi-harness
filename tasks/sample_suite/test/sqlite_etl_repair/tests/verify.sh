#!/usr/bin/env bash
set -euo pipefail
python3 -c '
import json, sqlite3
rep = json.load(open("etl_report.json"))
assert rep == {"valid_count": 2, "max_latency_ms": 180}, f"Bad report: {rep}"
conn = sqlite3.connect("events.db")
rows = conn.execute("SELECT id, service, latency_ms FROM events ORDER BY id").fetchall()
assert rows == [(1, "search", 45), (3, "billing", 180)], f"Bad sqlite rows: {rows}"
'
