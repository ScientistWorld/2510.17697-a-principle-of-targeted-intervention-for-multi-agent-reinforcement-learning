#!/usr/bin/env bash
set -euo pipefail

cd /home/user
bash scripts/baseline_scenario2.sh
bash scripts/method_scenario2.sh
bash scripts/evaluate.sh
python validate.py --compare
