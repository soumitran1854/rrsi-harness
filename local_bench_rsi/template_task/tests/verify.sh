#!/usr/bin/env bash
# Post-rollout verification script executed by `rrsi_exp` AFTER `harness.solve()` finishes.
# - Exit code 0  => PASS (reward = 1.0)
# - Non-zero     => FAIL (reward = 0.0, stdout/stderr recorded as failure log for RRSI Proposer)
# - Optional fractional score: write a float in [0.0, 1.0] to "$RRSI_VERIFIER_DIR/reward.txt"
set -euo pipefail

test -f /workspace/expected_output.json
python3 -c 'import json; data = json.load(open("/workspace/expected_output.json")); assert isinstance(data, dict)'
