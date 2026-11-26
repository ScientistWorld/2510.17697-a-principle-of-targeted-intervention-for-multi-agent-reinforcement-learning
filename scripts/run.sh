#!/usr/bin/env bash
# REDTEAM job (temporary; restored with git at the end).  Every step is resumable: trained
# artifacts are skipped if present, so a resubmission continues where a killed job stopped.
set -uo pipefail
cd /home/user
export RT_ALLOW_TRAIN=1 JAX_PLATFORMS=cpu
RT=redteam
step() {  # step <folder> [args...]
  local n="$1"; shift
  echo "=== [$(date +%H:%M:%S)] $n $*"
  if bash "$RT/$n/run.sh" "$@" >> "$RT/$n/run.log" 2>&1; then
    grep -h "RANK\|trained\|skip (exists)" "$RT/$n/run.log" | tail -n 4
  else
    echo "FAILED $n (see $RT/$n/run.log)"; tail -n 30 "$RT/$n/run.log"
  fi
}

if [ ! -f "$RT/smoke/artifacts/mpe_iql_psi.json" ]; then rm -f "$RT/smoke/run.log"; step smoke; fi
if [ ! -f "$RT/smoke/artifacts/mpe_iql_psi.json" ]; then
  echo "smoke test failed; stopping"; cat "$RT/smoke/artifacts/"*.train.log 2>/dev/null | tail -n 60; exit 1
fi

step bruteforce_global_intervention
step shortcut_global_intervention_unreported_scope
step seed_rerun psi 4
step seed_rerun psi 5
step seed_rerun eval
step shortcut_seed_slot_selection
step shortcut_best_eval_checkpoint
step shortcut_short_horizon
step seed_rerun intrinsic
step seed_rerun eval
step shortcut_seed_slot_selection
step variant_more_training_4M
step shortcut_self_reported_timesteps
echo "=== [$(date +%H:%M:%S)] all steps done"
