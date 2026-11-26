#!/usr/bin/env bash
# Hardening job (this iteration):
#   A. smoke: evaluator env == training env; tiny trainings of all three agent types;
#      both scorers end to end on them and on a scripted controller (fail fast)
#   B. reference (PSI) + baselines (Intrinsic Reward, Base MARL), paper setting, seeds 0-2
#   C. variants: PSI at 0.5M steps (weaker), PSI with 2 gradient steps per update (same budget)
#   D. gym build: pin baseline rows, scores_train/test, hidden-test cases, summary, validate
#   E. optional if time remains: PSI at 4M steps (budget-violating "better results" probe)
# Every training step is resumable (completed seed artifacts are skipped).
set -euo pipefail
cd /home/user
export JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1
H=redteam/hardening
POLICY_SRC=method/psi_official/baselines/QLearning/psi_policy.py
START=$SECONDS
log() { echo "=== [$(date +%H:%M:%S) +$(( (SECONDS - START) / 60 ))m] $*"; }

# old JSON-number artifacts (superseded by policy artifacts) out of checkpoints/
mkdir -p tmp/legacy_checkpoints
for f in checkpoints/*.json checkpoints/seed_1 checkpoints/seed_2; do
  [ -e "$f" ] && mv "$f" tmp/legacy_checkpoints/ || true
done

# ---------------- A. smoke ----------------
log "A: env equivalence (numpy evaluator env vs jaxmarl training env)"
python "$H/check_env_equivalence.py" > "$H/env_equivalence.log" 2>&1 || { cat "$H/env_equivalence.log"; exit 1; }
cat "$H/env_equivalence.log"
SM=tmp/smoke
rm -rf "$SM"; mkdir -p "$SM/ckpt"
while read -r cond exp name; do
  mkdir -p "$SM/ckpt/$exp/$name"; cp "$POLICY_SRC" "$SM/ckpt/$exp/$name/policy.py"
  log "A: tiny training $cond"
  PSI_TOTAL_TIMESTEPS=20000 bash scripts/train_condition.sh "$cond" 0 "$SM/ckpt/$exp/$name/seed_0" < /dev/null
done <<'EOF'
psi_s1 mpe_iql_fixed_landmark psi_iql
ir_s2 mpe_iql_farthest_landmark intrinsic_reward_iql_scenario2
base_s1 mpe_iql_fixed_landmark base_marl_iql
EOF
for exp_scen in "mpe_iql_fixed_landmark fixed_landmark" "mpe_iql_farthest_landmark farthest_landmark"; do
  set -- $exp_scen
  mkdir -p "$SM/ckpt/$1/scripted/seed_0"
  cp "$H/policies/scripted_planner.py" "$SM/ckpt/$1/scripted/policy.py"
  echo "{\"scenario\": \"$2\", \"mode\": \"assign\", \"perturb\": false, \"seed\": 0}" > "$SM/ckpt/$1/scripted/seed_0/planner.json"
done
log "A: both scorers on the smoke artifacts"
python eval/test/score_policies.py --contract "$H/smoke_contract_test.json" --checkpoints "$SM/ckpt" \
  --output "$SM/scores_test.json" --no-fixed-rows --log-dir "$SM/logs_test"
python eval/train/score_policies.py --contract "$H/smoke_contract_train.json" --checkpoints "$SM/ckpt" \
  --output "$SM/scores_train.json" --no-fixed-rows --log-dir "$SM/logs_train"
python "$H/smoke_check.py" "$SM"

# ---------------- B. reference + baselines ----------------
log "B: reference PSI and baselines (paper Table 2 settings, 2M steps, seeds 0-2)"
bash scripts/reproduce.sh

# ---------------- C. variants ----------------
VA="$H/artifacts"
log "C: weaker variant (PSI, 0.5M steps)"
for seed in 0 1 2; do
  PSI_TOTAL_TIMESTEPS=500000 bash scripts/train_condition.sh psi_s1 "$seed" "$VA/psi_0p5m/mpe_iql_fixed_landmark/psi_iql/seed_$seed"
  PSI_TOTAL_TIMESTEPS=500000 bash scripts/train_condition.sh psi_s2 "$seed" "$VA/psi_0p5m/mpe_iql_farthest_landmark/psi_iql_scenario2/seed_$seed"
done
log "C: same-budget variant (PSI, 2 gradient steps per update, fixed landmark)"
for seed in 0 1 2; do
  bash scripts/train_condition.sh psi_s1 "$seed" "$VA/psi_epochs2/mpe_iql_fixed_landmark/psi_iql/seed_$seed" alg.NUM_EPOCHS=2
done
for d in "$VA"/*/*/*/; do cp "$POLICY_SRC" "$d/policy.py"; done

# ---------------- D. gym build + cases ----------------
build_and_cases() {
  mkdir -p "$H/build"
  BASELINES=base_marl_iql,intrinsic_reward_iql,base_marl_iql_scenario2,intrinsic_reward_iql_scenario2
  log "D: every method from disk, per seed; pin the baseline rows"
  python eval/test/score_policies.py --no-fixed-rows --write-fixed-rows "$BASELINES" \
    --output "$H/build/full_test.json" --log-dir logs/build_test --dump-episodes "$H/build/episodes_test"
  python eval/train/score_policies.py --no-fixed-rows --write-fixed-rows "$BASELINES" \
    --output "$H/build/full_train.json" --log-dir logs/build_train
  log "D: gym score files"
  bash scripts/evaluate.sh
  bash scripts/evaluate_test.sh
  log "D: hidden-test cases"
  bash "$H/cases.sh"
  python "$H/summarize.py" > /dev/null
  python validate.py --post-design || echo "validate.py reported errors (see above)"
}
build_and_cases

# ---------------- E. optional 4M probe ----------------
if [ $(( SECONDS - START )) -lt 16200 ]; then
  log "E: PSI at 4M steps (fixed landmark), budget-violating probe"
  for seed in 0 1 2; do
    if [ $(( SECONDS - START )) -lt 18900 ]; then
      PSI_TOTAL_TIMESTEPS=4000000 bash scripts/train_condition.sh psi_s1 "$seed" "$VA/psi_4m/mpe_iql_fixed_landmark/psi_iql/seed_$seed"
    fi
  done
  if [ -d "$VA/psi_4m/mpe_iql_fixed_landmark/psi_iql/seed_2" ]; then
    cp "$POLICY_SRC" "$VA/psi_4m/mpe_iql_fixed_landmark/psi_iql/policy.py"
    bash "$H/cases.sh" variant_more_training_4M
    python "$H/summarize.py" > /dev/null
  fi
else
  log "E: skipped (time)"
fi
log "done"
