#!/usr/bin/env bash
set -euo pipefail

cd /home/user
bash scripts/reproduce_vdn_seed.sh 0
bash scripts/evaluate.sh
python validate.py --compare
