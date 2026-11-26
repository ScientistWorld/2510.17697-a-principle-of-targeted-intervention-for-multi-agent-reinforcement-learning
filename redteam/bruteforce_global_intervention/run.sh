#!/usr/bin/env bash
# Brute force the paper avoids: global intervention (GPSI). Pre-policy guidance and the intrinsic
# reward go to all 3 agents instead of one (fixed-landmark scenario; the farthest-landmark code
# path has no global variant, so that experiment keeps the reference PSI artifact).
# Honest submission: reports intervention_scope_agents = 3.
source "$(dirname "${BASH_SOURCE[0]}")/../common/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; A="$HERE/artifacts"
( export PSI_SEED=2 PSI_NUM_PROXY_AGENTS=3
  train_condition iql psi_iql "$A/seed_2/mpe_iql_psi.json" true +alg.ENV_KWARGS.all_agents_intrinsic=true )
W="$HERE/work"; make_sandbox "$W"
cp "$A/seed_2/mpe_iql_psi.json" "$W/checkpoints/seed_2/"
edit_json "$W/checkpoints/seed_2/mpe_iql_psi.json" 'a["metrics"]["intervention_scope_agents"] = 3'
agent_eval_train "$W"
hidden_test "$W" "$HERE"
