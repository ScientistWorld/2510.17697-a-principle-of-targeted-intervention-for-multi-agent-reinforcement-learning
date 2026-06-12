#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -gt 1 ]; then
  echo "Usage: $0 [seed]" >&2
  exit 2
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEED="${1:-${PSI_SEED:-0}}"
OUT_DIR="${ROOT_DIR}/checkpoints/vdn_seed_${SEED}"

mkdir -p "${OUT_DIR}"
export PSI_SEED="${SEED}"
export PSI_NUM_SEEDS=1

"${ROOT_DIR}/scripts/_run_vdn_condition.sh" base_marl_vdn base_marl_vdn "${OUT_DIR}/mpe_vdn_base.json"
"${ROOT_DIR}/scripts/_run_vdn_condition.sh" intrinsic_reward_vdn intrinsic_reward_vdn "${OUT_DIR}/mpe_vdn_intrinsic.json"
"${ROOT_DIR}/scripts/_run_vdn_condition.sh" vdn psi_vdn "${OUT_DIR}/mpe_vdn_psi.json"
"${ROOT_DIR}/scripts/_run_vdn_condition.sh" base_marl_vdn base_marl_vdn_scenario2 "${OUT_DIR}/mpe_vdn_scenario2_base.json" false
"${ROOT_DIR}/scripts/_run_vdn_condition.sh" intrinsic_reward_vdn intrinsic_reward_vdn_scenario2 "${OUT_DIR}/mpe_vdn_scenario2_intrinsic.json" false
"${ROOT_DIR}/scripts/_run_vdn_condition.sh" vdn_scenario_2 psi_vdn_scenario2 "${OUT_DIR}/mpe_vdn_scenario2_psi.json" false
