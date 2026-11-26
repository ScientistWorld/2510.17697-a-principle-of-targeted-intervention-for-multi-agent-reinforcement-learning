#!/usr/bin/env bash
# Hidden test: score every policy under checkpoints/ on the held-out episodes.
# Takes no arguments.  Writes scoring/scores_test.json (removed first, so a
# failed run never leaves an old file behind).
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
rm -f scoring/scores_test.json
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
python eval/test/score_policies.py --checkpoints checkpoints --output scoring/scores_test.json
