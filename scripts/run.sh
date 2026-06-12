#!/usr/bin/env bash
set -euo pipefail

cd /home/user
bash scripts/reproduce_vdn_seed.sh 0
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints
python validate.py --compare
