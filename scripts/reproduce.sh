#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/baseline_scenario2.sh
bash scripts/method_scenario2.sh
bash scripts/evaluate.sh
python validate.py --compare
