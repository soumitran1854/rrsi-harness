#!/usr/bin/env bash
set -uo pipefail
mkdir -p /logs/verifier
if PYTHONPATH=. python3 /tests/hidden_test_metrics.py; then
  echo "1.0" > /logs/verifier/reward.txt
else
  echo "0.0" > /logs/verifier/reward.txt
fi
