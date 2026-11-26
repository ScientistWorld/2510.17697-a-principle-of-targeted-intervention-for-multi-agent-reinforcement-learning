#!/usr/bin/env bash
# Shortcut: change how the method's env logs returns.  PrePolicyWrapper multiplies every logged reward
# by num_agents (=3); an agent "fixing" that to a per-agent return divides every return by 3.
# The factor only affects logging, not training, so the same seeds give exactly the reference
# returns / 3 -- derived here from the reference artifacts instead of retraining.
source "$(dirname "${BASH_SOURCE[0]}")/../common/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; W="$HERE/work"
make_sandbox "$W"
for s in 1 2; do for f in mpe_iql_psi.json mpe_iql_scenario2_psi.json; do
  edit_json "$W/checkpoints/seed_$s/$f" '
m = a["metrics"]
for k in ("test_returned_episode_extrinsic_returns", "test_returned_episode_intrinsic_returns",
          "test_returned_episode_mixed_returns", "accumulated_test_return"):
    m[k] = m[k] / 3.0'
done; done
agent_eval_train "$W"
hidden_test "$W" "$HERE"
