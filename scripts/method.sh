#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"${ROOT_DIR}/scripts/_run_iql_condition.sh" iql psi_iql "${ROOT_DIR}/checkpoints/mpe_iql_psi.json"
