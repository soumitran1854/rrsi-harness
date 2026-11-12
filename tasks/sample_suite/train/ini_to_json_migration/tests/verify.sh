#!/usr/bin/env bash
set -euo pipefail
python3 -c '
import json
cfg = json.load(open("config.json"))
assert cfg == {
    "server": {"host": "127.0.0.1", "port": 8080, "debug": True},
    "limits": {"max_conns": 120, "strict": False},
}, f"Unexpected config.json: {cfg}"
'
