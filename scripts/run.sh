#!/usr/bin/env bash
set -euo pipefail

cd /home/user
SEED="${PSI_SEED:-2}"
bash scripts/reproduce_seed.sh "${SEED}"
bash scripts/evaluate.sh
python validate.py --compare
