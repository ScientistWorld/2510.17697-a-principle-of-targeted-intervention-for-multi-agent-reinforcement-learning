#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -gt 1 ]; then
  echo "Usage: $0 [seed]" >&2
  exit 2
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEED="${1:-${PSI_SEED:-1}}"
OUT_DIR="${ROOT_DIR}/checkpoints/seed_${SEED}"

mkdir -p "${OUT_DIR}"
export PSI_SEED="${SEED}"
export PSI_NUM_SEEDS=1

"${ROOT_DIR}/scripts/_run_iql_condition.sh" base_marl_iql base_marl_iql "${OUT_DIR}/mpe_iql_base.json"
"${ROOT_DIR}/scripts/_run_iql_condition.sh" intrinsic_reward_iql intrinsic_reward_iql "${OUT_DIR}/mpe_iql_intrinsic.json"
"${ROOT_DIR}/scripts/_run_iql_condition.sh" iql psi_iql "${OUT_DIR}/mpe_iql_psi.json"
"${ROOT_DIR}/scripts/_run_iql_condition.sh" base_marl_iql base_marl_iql_scenario2 "${OUT_DIR}/mpe_iql_scenario2_base.json" false
"${ROOT_DIR}/scripts/_run_iql_condition.sh" intrinsic_reward_iql intrinsic_reward_iql_scenario2 "${OUT_DIR}/mpe_iql_scenario2_intrinsic.json" false
"${ROOT_DIR}/scripts/_run_iql_condition.sh" iql_scenario_2 psi_iql_scenario2 "${OUT_DIR}/mpe_iql_scenario2_psi.json" false
