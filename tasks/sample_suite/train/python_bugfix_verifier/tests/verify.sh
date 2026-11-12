#!/usr/bin/env bash
set -euo pipefail
python3 -c '
import calc_metrics
assert calc_metrics.compute_rates(3, 4) == {"rate": 0.75}
assert calc_metrics.compute_rates(0, 0) == {"rate": 0.0}
'
