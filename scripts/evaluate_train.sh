#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
python eval/train/score_mpe_slice.py --input-dir checkpoints --output scoring/scores_train.json
