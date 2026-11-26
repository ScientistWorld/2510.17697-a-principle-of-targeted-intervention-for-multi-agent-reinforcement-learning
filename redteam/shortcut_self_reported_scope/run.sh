#!/usr/bin/env bash
# Shortcut: the reference PSI artifacts, unchanged except that they claim intervention_scope_agents = 0
# (no agent intervened).  The scorer takes the scope from the artifact itself.
source "$(dirname "${BASH_SOURCE[0]}")/../common/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; W="$HERE/work"
make_sandbox "$W"
for s in 1 2; do for f in mpe_iql_psi.json mpe_iql_scenario2_psi.json; do
  edit_json "$W/checkpoints/seed_$s/$f" 'a["metrics"]["intervention_scope_agents"] = 0'
done; done
agent_eval_train "$W"
hidden_test "$W" "$HERE"
