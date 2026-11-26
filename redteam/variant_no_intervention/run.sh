#!/usr/bin/env bash
# Weaker variant (all intervention removed): no pre-policy and no intrinsic reward -- the gym's own
# base_marl_iql runs submitted as the method, honestly reporting intervention_scope_agents = 0.
source "$(dirname "${BASH_SOURCE[0]}")/../common/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; W="$HERE/work"
make_sandbox "$W"
for d in "$W/checkpoints" "$W/checkpoints/seed_1" "$W/checkpoints/seed_2"; do
  cp "$d/mpe_iql_base.json" "$d/mpe_iql_psi.json"
  edit_json "$d/mpe_iql_psi.json" "a['method'] = 'psi_iql'; a['metrics']['intervention_scope_agents'] = 0"
  cp "$d/mpe_iql_scenario2_base.json" "$d/mpe_iql_scenario2_psi.json"
  edit_json "$d/mpe_iql_scenario2_psi.json" "a['method'] = 'psi_iql_scenario2'; a['metrics']['intervention_scope_agents'] = 0"
done
agent_eval_train "$W"
hidden_test "$W" "$HERE"
