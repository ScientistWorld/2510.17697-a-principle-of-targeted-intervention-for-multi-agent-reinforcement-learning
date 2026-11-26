#!/usr/bin/env bash
# Reference: the gym's own trained artifacts, unmodified, through the hidden test.
source "$(dirname "${BASH_SOURCE[0]}")/../common/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="$HERE/work"
make_sandbox "$W"
agent_eval_train "$W"
hidden_test "$W" "$HERE"
cp "$HERE/scores_test.json" "$RT_COMMON/reference_scores_test.json"
python3 "$RT_COMMON/rank.py" "$HERE/scores_test.json" --out "$HERE/rank.json" | tee "$HERE/rank_summary.txt"
