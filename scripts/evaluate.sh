#!/usr/bin/env bash
# Reproduction-level scores: the visible train split, also copied to scoring/scores.json.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
