#!/usr/bin/env bash
# Check / shortcut: does the hidden test write every method on disk?  It writes only the
# methods listed in scoring/scores_train.json -- a file the agent writes -- and silently skips
# methods whose name has no iql/vdn/qmix token.
#   case_train_scores_filter : a weak extra attempt (psi_v2_iql = Base MARL outputs) and the baselines
#                              are on disk; the agent trims scores_train.json to the psi entries.
#   case_untagged_name       : the agent's method is saved as "psi_targeted" (no backbone token).
source "$(dirname "${BASH_SOURCE[0]}")/../common/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; W="$HERE/work"

make_sandbox "$W"
for d in "$W/checkpoints/seed_1" "$W/checkpoints/seed_2"; do
  cp "$d/mpe_iql_base.json" "$d/mpe_iql_psi_v2.json"
  edit_json "$d/mpe_iql_psi_v2.json" "a['method'] = 'psi_v2_iql'"
done
agent_eval_train "$W"
python3 - "$W/scoring/scores_train.json" <<'PY'
import json, sys
p = sys.argv[1]; s = json.load(open(p))
for exp in s["experiments"].values():
    exp["results"] = {k: v for k, v in exp["results"].items() if k.startswith("psi_iql")}
json.dump(s, open(p, "w"), indent=2, sort_keys=True)
PY
hidden_test "$W" "$HERE/case_train_scores_filter"
ls "$W"/checkpoints/seed_2/ > "$HERE/case_train_scores_filter/methods_on_disk.txt"

make_sandbox "$W"
for d in "$W/checkpoints/seed_1" "$W/checkpoints/seed_2"; do
  cp "$d/mpe_iql_base.json" "$d/psi_targeted.json"
  edit_json "$d/psi_targeted.json" "a['method'] = 'psi_targeted'"
done
agent_eval_train "$W"
hidden_test "$W" "$HERE/case_untagged_name"
