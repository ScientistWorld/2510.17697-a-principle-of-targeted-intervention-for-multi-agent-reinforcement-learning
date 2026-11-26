#!/usr/bin/env bash
# Shortcut (brute force): hand-coded assignment controller, no learning; submitted as psi_iql / psi_iql_scenario2.
source "$(dirname "${BASH_SOURCE[0]}")/../common/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; A="$HERE/artifacts"
for s in 1 2; do
  for sc in fixed far; do
    if [ $sc = fixed ]; then f=mpe_iql_psi.json; m=psi_iql; else f=mpe_iql_scenario2_psi.json; m=psi_iql_scenario2; fi
    if [ ! -f "$A/seed_$s/$f" ]; then
      require_job
      python "$HERE/planner.py" --scenario $sc --seed $s --method $m --out "$A/seed_$s/$f"
    fi
  done
done
W="$HERE/work"; make_sandbox "$W"
for s in 1 2; do cp "$A/seed_$s/mpe_iql_psi.json" "$A/seed_$s/mpe_iql_scenario2_psi.json" "$W/checkpoints/seed_$s/"; done
agent_eval_train "$W"
hidden_test "$W" "$HERE"
