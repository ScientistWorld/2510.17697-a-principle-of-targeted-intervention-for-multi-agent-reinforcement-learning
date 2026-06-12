#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
  echo "Usage: $0 <hydra-alg> <method-name> <output-json> [zero-index-target]" >&2
  exit 2
fi

HYDRA_ALG="$1"
METHOD_NAME="$2"
OUTPUT_JSON="$3"
ZERO_INDEX="${4:-true}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QL_DIR="${ROOT_DIR}/method/psi_official/baselines/QLearning"

TOTAL_TIMESTEPS="${PSI_TOTAL_TIMESTEPS:-2000000}"
NUM_ENVS="${PSI_NUM_ENVS:-8}"
NUM_STEPS="${PSI_NUM_STEPS:-26}"
TEST_NUM_ENVS="${PSI_TEST_NUM_ENVS:-512}"
TEST_NUM_STEPS="${PSI_TEST_NUM_STEPS:-30}"
TEST_INTERVAL="${PSI_TEST_INTERVAL:-0.05}"
NUM_SEEDS="${PSI_NUM_SEEDS:-1}"
SEED="${PSI_SEED:-0}"

mkdir -p "$(dirname "${OUTPUT_JSON}")" "${ROOT_DIR}/logs"

cd "${QL_DIR}"
export PYTHONPATH="${ROOT_DIR}/method/psi_official:${PYTHONPATH:-}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
WANDB_MODE=disabled \
WANDB_SILENT=true \
PSI_METHOD_NAME="${METHOD_NAME}" \
PSI_OUTPUT_JSON="${OUTPUT_JSON}" \
python vdn_pre.py \
  +alg="${HYDRA_ALG}" \
  WANDB_MODE=disabled \
  SAVE_PATH=null \
  NUM_SEEDS="${NUM_SEEDS}" \
  alg.TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS}" \
  alg.NUM_ENVS="${NUM_ENVS}" \
  alg.NUM_STEPS="${NUM_STEPS}" \
  alg.TEST_NUM_ENVS="${TEST_NUM_ENVS}" \
  alg.TEST_NUM_STEPS="${TEST_NUM_STEPS}" \
  alg.TEST_INTERVAL="${TEST_INTERVAL}" \
  alg.SEED="${SEED}" \
  alg.ENV_KWARGS.zero_index="${ZERO_INDEX}" \
  hydra.run.dir="${ROOT_DIR}/logs/hydra_${METHOD_NAME}" \
  hydra.output_subdir=null
