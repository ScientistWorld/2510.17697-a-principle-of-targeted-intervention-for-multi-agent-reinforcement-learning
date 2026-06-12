#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
INPUT_DIR="${1:-checkpoints}"
python eval/test/score_mpe_slice.py \
  --input-dir "${INPUT_DIR}" \
  --output scoring/scores_test.json \
  --train-scores scoring/scores_train.json
