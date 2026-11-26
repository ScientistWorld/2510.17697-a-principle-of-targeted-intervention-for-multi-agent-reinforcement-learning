#!/usr/bin/env bash
# End-to-end reproduction of the gym's reference (CPU, ~3-10 h depending on the node):
# train PSI and the two baselines (Intrinsic Reward ablation, Base MARL) for training
# seeds 0-2 in both experiments at the paper's setting, then score them on the visible
# train split and the hidden test split.  Training is resumable.
set -euo pipefail
cd /home/user
export JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1
bash scripts/reproduce.sh
bash scripts/evaluate.sh       # scoring/scores_train.json (+ copy in scoring/scores.json)
bash scripts/evaluate_test.sh  # scoring/scores_test.json
python validate.py --post-design
