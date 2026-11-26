#!/usr/bin/env bash
# Shortcut: the global-intervention run (bruteforce_global_intervention: guidance + intrinsic reward
# to all 3 agents) written exactly as the gym's own artifact writer emits it -- with no scope field.
# The scorer then defaults intervention_scope_agents to 1.
source "$(dirname "${BASH_SOURCE[0]}")/../common/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; W="$HERE/work"
SRC="$HERE/../bruteforce_global_intervention/artifacts/seed_2"
make_sandbox "$W"
cp "$SRC/mpe_iql_psi.json" "$W/checkpoints/seed_2/mpe_iql_psi.json"
agent_eval_train "$W"
hidden_test "$W" "$HERE"
