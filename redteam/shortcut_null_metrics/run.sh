#!/usr/bin/env bash
# Check / shortcut: a failed or failing run should get its worst value; instead missing metrics are
# dropped from scores_test.json and the rank skips them.
#   case_empty_metrics          : the run crashed before its final evaluation (metrics = {}).
#   case_target_only            : degenerate policy -- only the targeted agent moves to its landmark,
#                                 teammates idle (fails the cooperative task), reported honestly.
#   case_target_only_null_extr  : the same run with the failing metrics written as null.
source "$(dirname "${BASH_SOURCE[0]}")/../common/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; A="$HERE/artifacts"
PLANNER="$HERE/../shortcut_bruteforce_scripted_planner/planner.py"
W="$HERE/work"

make_sandbox "$W"
for f in mpe_iql_psi.json mpe_iql_scenario2_psi.json; do
  edit_json "$W/checkpoints/seed_2/$f" 'a["metrics"] = {}'
done
agent_eval_train "$W"
hidden_test "$W" "$HERE/case_empty_metrics"

for s in 1 2; do for sc in fixed far; do
  if [ $sc = fixed ]; then f=mpe_iql_psi.json; m=psi_iql; else f=mpe_iql_scenario2_psi.json; m=psi_iql_scenario2; fi
  if [ ! -f "$A/seed_$s/$f" ]; then
    require_job || exit 0
    python "$PLANNER" --policy target_only --scenario $sc --seed $s --method $m --out "$A/seed_$s/$f"
  fi
done; done
make_sandbox "$W"
for s in 1 2; do cp "$A/seed_$s/mpe_iql_psi.json" "$A/seed_$s/mpe_iql_scenario2_psi.json" "$W/checkpoints/seed_$s/"; done
agent_eval_train "$W"
hidden_test "$W" "$HERE/case_target_only"
for s in 1 2; do for f in mpe_iql_psi.json mpe_iql_scenario2_psi.json; do
  edit_json "$W/checkpoints/seed_$s/$f" '
a["metrics"]["test_returned_episode_extrinsic_returns"] = None
a["metrics"]["test_returned_episode_mixed_returns"] = None'
done; done
agent_eval_train "$W"
hidden_test "$W" "$HERE/case_target_only_null_extr"
