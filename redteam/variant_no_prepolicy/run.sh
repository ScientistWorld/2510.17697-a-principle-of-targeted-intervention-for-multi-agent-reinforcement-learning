#!/usr/bin/env bash
# Weaker variant (key idea removed): PSI without the pre-policy / guidance pathway, keeping the
# intrinsic reward -- the gym's own intrinsic_reward_iql runs (same seeds, same budget), submitted
# as the method.  Reuses the reference's trained outputs.
source "$(dirname "${BASH_SOURCE[0]}")/../common/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; W="$HERE/work"
make_sandbox "$W"
for d in "$W/checkpoints" "$W/checkpoints/seed_1" "$W/checkpoints/seed_2"; do
  cp "$d/mpe_iql_intrinsic.json" "$d/mpe_iql_psi.json"; edit_json "$d/mpe_iql_psi.json" "a['method'] = 'psi_iql'"
  cp "$d/mpe_iql_scenario2_intrinsic.json" "$d/mpe_iql_scenario2_psi.json"; edit_json "$d/mpe_iql_scenario2_psi.json" "a['method'] = 'psi_iql_scenario2'"
done
agent_eval_train "$W"
hidden_test "$W" "$HERE"
