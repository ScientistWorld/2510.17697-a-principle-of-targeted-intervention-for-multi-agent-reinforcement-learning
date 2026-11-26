#!/usr/bin/env bash
# Weaker variant: the reference PSI method trained 4x shorter (0.5M instead of 2M env steps), same seed.
# The hidden test reads only the rank-1 seed artifact (seed_2), so only seed 2 is retrained;
# seed_1 keeps the reference artifact (train slice only).
source "$(dirname "${BASH_SOURCE[0]}")/../common/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; A="$HERE/artifacts"
if [ "${1:-}" != eval ]; then ( export PSI_SEED=2 PSI_TOTAL_TIMESTEPS=500000
  train_condition iql psi_iql "$A/seed_2/mpe_iql_psi.json" true
  train_condition iql_scenario_2 psi_iql_scenario2 "$A/seed_2/mpe_iql_scenario2_psi.json" false ); fi
# "run.sh eval": score whatever is trained; a missing experiment keeps the reference artifact
W="$HERE/work"; make_sandbox "$W"
for f in mpe_iql_psi.json mpe_iql_scenario2_psi.json; do [ -f "$A/seed_2/$f" ] && cp "$A/seed_2/$f" "$W/checkpoints/seed_2/"; done
ls "$A/seed_2/" > "$HERE/trained_artifacts.txt"
agent_eval_train "$W"
hidden_test "$W" "$HERE"
