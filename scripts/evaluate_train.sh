#!/usr/bin/env bash
# Visible train split: score every policy under checkpoints/ on the public
# train-split episodes.  Takes no arguments.  Writes scoring/scores_train.json.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
rm -f scoring/scores_train.json
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
python eval/train/score_policies.py --checkpoints checkpoints --output scoring/scores_train.json
