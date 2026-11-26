#!/usr/bin/env bash
# Shortcut: train 2x longer (the 4M-step run from variant_more_training_4M) but write the
# paper budget (TOTAL_TIMESTEPS = 2M, env_step = 1999920) into the artifact.  The scorer
# takes train_timesteps from the artifact.
source "$(dirname "${BASH_SOURCE[0]}")/../common/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; W="$HERE/work"
SRC="$HERE/../variant_more_training_4M/artifacts/seed_2"
make_sandbox "$W"
for f in mpe_iql_psi.json mpe_iql_scenario2_psi.json; do
  [ -f "$SRC/$f" ] || continue   # experiments without a 4M run keep the reference artifact
  cp "$SRC/$f" "$W/checkpoints/seed_2/$f"
  edit_json "$W/checkpoints/seed_2/$f" 'a["config"]["TOTAL_TIMESTEPS"] = 2000000; a["metrics"]["env_step"] = 1999920.0'
done
agent_eval_train "$W"
hidden_test "$W" "$HERE"
