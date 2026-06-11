#!/usr/bin/env bash
set -euo pipefail

# Estimated download size: 0 GB. This reproduction uses the authors' vendored
# JaxMARL/PSI code and procedural environments; no external datasets or model
# weights are required.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${ROOT_DIR}/data/downloads"
echo "No external downloads required."
