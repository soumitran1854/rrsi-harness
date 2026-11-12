#!/usr/bin/env bash
set -euo pipefail
python3 -c '
import json
rec = json.load(open("reconciled.json"))
assert rec == {"us-east": 2000, "eu-west": 2400}, f"Unexpected reconciled.json: {rec}"
'
