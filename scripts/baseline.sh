#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"${ROOT_DIR}/scripts/_run_iql_condition.sh" base_marl_iql base_marl_iql "${ROOT_DIR}/checkpoints/mpe_iql_base.json"
"${ROOT_DIR}/scripts/_run_iql_condition.sh" intrinsic_reward_iql intrinsic_reward_iql "${ROOT_DIR}/checkpoints/mpe_iql_intrinsic.json"
