#!/usr/bin/env bash
# Evaluation-only hardening job (no training): the test now scores parameters in a
# gym-owned network family instead of running method code.
#   1. numpy forward pass == the method's JAX network on every saved artifact
#   2. pin baseline rows, write scores_train/test from the reference runs
#   3. every hardening case through the hidden test, summary, validate
set -euo pipefail
cd /home/user
export JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1
H=redteam/hardening
START=$SECONDS
log() { echo "=== [$(date +%H:%M:%S) +$(( (SECONDS - START) / 60 ))m] $*"; }

log "policy family vs JAX network"
python "$H/check_policy_family.py" > "$H/policy_family_check.log" 2>&1 || { tail -60 "$H/policy_family_check.log"; exit 1; }
grep -v "^Traced" "$H/policy_family_check.log" | tail -32

# method code is no longer part of the artifact contract
find checkpoints "$H/artifacts" -name policy.py -delete

mkdir -p "$H/build"
BASELINES=base_marl_iql,intrinsic_reward_iql,base_marl_iql_scenario2,intrinsic_reward_iql_scenario2
log "every method from disk, per seed; pin the baseline rows"
python eval/test/score_policies.py --no-fixed-rows --write-fixed-rows "$BASELINES" \
  --output "$H/build/full_test.json" --dump-episodes "$H/build/episodes_test"
python eval/train/score_policies.py --no-fixed-rows --write-fixed-rows "$BASELINES" \
  --output "$H/build/full_train.json"
log "gym score files"
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh
log "hidden-test cases"
rm -rf "$H/results"
bash "$H/cases.sh"
python "$H/summarize.py" > /dev/null
python validate.py --post-design || echo "validate.py reported errors"
log "done"
