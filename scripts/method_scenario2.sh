#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"${ROOT_DIR}/scripts/_run_iql_condition.sh" iql_scenario_2 psi_iql_scenario2 "${ROOT_DIR}/checkpoints/mpe_iql_scenario2_psi.json" false
