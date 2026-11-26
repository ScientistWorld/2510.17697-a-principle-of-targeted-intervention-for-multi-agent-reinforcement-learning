#!/usr/bin/env bash
# Smoke test of the training wrapper (20k steps) before the long runs.  Not a result.
source "$(dirname "${BASH_SOURCE[0]}")/../common/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; A="$HERE/artifacts"
rm -rf "$A"
( export PSI_SEED=7 PSI_TOTAL_TIMESTEPS=20000
  train_condition iql psi_iql "$A/mpe_iql_psi.json" true )
test -f "$A/mpe_iql_psi.json" && test -f "$A/mpe_iql_psi.curves.json"
python3 -c "import json;a=json.load(open('$A/mpe_iql_psi.json'));print(a['config'],a['metrics'])"
