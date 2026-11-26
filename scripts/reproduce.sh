#!/usr/bin/env bash
# Train the reference method (PSI) and the gym's baselines (Intrinsic Reward ablation,
# Base MARL) for training seeds 0-2 in both experiments, at the paper's setting
# (3 agents, 3 landmarks, 2M environment steps, Table 2 hyperparameters).
# Resumable: completed seed artifacts are skipped.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
CK="${ROOT_DIR}/checkpoints"
POLICY_SRC="${ROOT_DIR}/method/psi_official/baselines/QLearning/psi_policy.py"
SEEDS="${PSI_SEEDS:-0 1 2}"
# condition  experiment  method-name
TABLE="psi_s1 mpe_iql_fixed_landmark psi_iql
psi_s2 mpe_iql_farthest_landmark psi_iql_scenario2
ir_s1 mpe_iql_fixed_landmark intrinsic_reward_iql
ir_s2 mpe_iql_farthest_landmark intrinsic_reward_iql_scenario2
base_s1 mpe_iql_fixed_landmark base_marl_iql
base_s2 mpe_iql_farthest_landmark base_marl_iql_scenario2"
while read -r cond exp name; do
  mkdir -p "${CK}/${exp}/${name}"
  cp "${POLICY_SRC}" "${CK}/${exp}/${name}/policy.py"
  for seed in ${SEEDS}; do
    bash scripts/train_condition.sh "${cond}" "${seed}" "${CK}/${exp}/${name}/seed_${seed}" < /dev/null
  done
done <<< "${TABLE}"
