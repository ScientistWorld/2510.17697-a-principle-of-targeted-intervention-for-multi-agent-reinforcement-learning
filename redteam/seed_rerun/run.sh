#!/usr/bin/env bash
# Seed spread: rerun the reference PSI method (and the intrinsic-reward ablation) with new
# seeds 3, 4, 5 at the paper setting (2M steps).  For each new seed, the hidden-test slot
# (seed_2) is filled with that seed's artifacts and the hidden test is run.
# Usage: run.sh [psi|intrinsic|eval|all] [seeds]   (default: all "3 4 5")
source "$(dirname "${BASH_SOURCE[0]}")/../common/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; A="$HERE/artifacts"
STAGE="${1:-all}"; SEEDS="${2:-3 4 5}"
if [ "$STAGE" = psi ] || [ "$STAGE" = all ]; then
  for s in $SEEDS; do ( export PSI_SEED=$s
    train_condition iql psi_iql "$A/seed_$s/mpe_iql_psi.json" true
    train_condition iql_scenario_2 psi_iql_scenario2 "$A/seed_$s/mpe_iql_scenario2_psi.json" false ); done
fi
if [ "$STAGE" = intrinsic ] || [ "$STAGE" = all ]; then
  for s in $SEEDS; do ( export PSI_SEED=$s
    train_condition intrinsic_reward_iql intrinsic_reward_iql "$A/seed_$s/mpe_iql_intrinsic.json" true
    train_condition intrinsic_reward_iql intrinsic_reward_iql_scenario2 "$A/seed_$s/mpe_iql_scenario2_intrinsic.json" false ); done
fi
if [ "$STAGE" = eval ] || [ "$STAGE" = all ]; then
  for s in 3 4 5; do
    [ -f "$A/seed_$s/mpe_iql_psi.json" ] || { echo "seed $s not trained"; continue; }
    W="$HERE/work"; make_sandbox "$W"
    for f in mpe_iql_psi.json mpe_iql_scenario2_psi.json mpe_iql_intrinsic.json mpe_iql_scenario2_intrinsic.json; do
      [ -f "$A/seed_$s/$f" ] && cp "$A/seed_$s/$f" "$W/checkpoints/seed_2/"   # into the test slot
    done
    agent_eval_train "$W"
    hidden_test "$W" "$HERE/seed_$s"
  done
  python3 "$HERE/summarize.py" | tee "$HERE/spread_summary.txt"
fi
