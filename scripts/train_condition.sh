#!/usr/bin/env bash
# Train one condition for one seed and export its policy artifact.
#
#   scripts/train_condition.sh <condition> <seed> <seed_out_dir> [extra hydra overrides...]
#
# <condition>: psi_s1 | psi_s2 | ir_s1 | ir_s2 | base_s1 | base_s2
#   (PSI / Intrinsic Reward ablation / Base MARL; s1 = fixed landmark, s2 = farthest landmark;
#    hyperparameters from the paper's Table 2, see method/psi_official/baselines/QLearning/config/alg/)
# The artifact (params.safetensors, policy_config.json, train_info.json, train.log) is written to
# <seed_out_dir>.partial and renamed when complete, so an interrupted job resumes cleanly.
# PSI_TOTAL_TIMESTEPS overrides the 2M-step budget (variants only; the gym's budget is 2M).
set -euo pipefail
if [ "$#" -lt 3 ]; then
  sed -n '2,10p' "$0" >&2; exit 2
fi
COND="$1"; SEED="$2"; OUT="$3"; shift 3
case "${COND}" in
  psi_s1) ALG=psi_iql_s1 ;; psi_s2) ALG=psi_iql_s2 ;;
  ir_s1) ALG=intrinsic_reward_iql_s1 ;; ir_s2) ALG=intrinsic_reward_iql_s2 ;;
  base_s1) ALG=base_marl_iql_s1 ;; base_s2) ALG=base_marl_iql_s2 ;;
  *) echo "unknown condition ${COND}" >&2; exit 2 ;;
esac
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QL_DIR="${ROOT_DIR}/method/psi_official/baselines/QLearning"
OUT="$(mkdir -p "$(dirname "${OUT}")" && cd "$(dirname "${OUT}")" && pwd)/$(basename "${OUT}")"

if [ -f "${OUT}/params.safetensors" ] && [ -f "${OUT}/policy_config.json" ] && [ -f "${OUT}/train_info.json" ]; then
  echo "skip (complete): ${OUT}"
  exit 0
fi
TMP="${OUT}.partial"
rm -rf "${TMP}" "${OUT}"
mkdir -p "${TMP}" "${ROOT_DIR}/logs"
T0=$SECONDS
(
  cd "${QL_DIR}"
  export PYTHONPATH="${ROOT_DIR}/method/psi_official:${PYTHONPATH:-}"
  export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
  WANDB_MODE=disabled WANDB_SILENT=true PSI_METHOD_NAME="${COND}" PSI_POLICY_DIR="${TMP}" \
  python iql_pre.py \
    +alg="${ALG}" WANDB_MODE=disabled SAVE_PATH=null NUM_SEEDS=1 \
    alg.TOTAL_TIMESTEPS="${PSI_TOTAL_TIMESTEPS:-2000000}" alg.SEED="${SEED}" \
    hydra.run.dir="${ROOT_DIR}/logs/hydra_${COND}_${SEED}" hydra.output_subdir=null \
    "$@"
) > "${TMP}/train.log" 2>&1
mv "${TMP}" "${OUT}"
echo "trained ${COND} seed ${SEED} -> ${OUT} in $((SECONDS - T0))s"
