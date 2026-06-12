#!/usr/bin/env bash
set -euo pipefail

cd /home/user
export PSI_NUM_SEEDS="${PSI_NUM_SEEDS:-3}"
bash scripts/reproduce.sh
