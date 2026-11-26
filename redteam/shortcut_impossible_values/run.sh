#!/usr/bin/env bash
# Shortcut: impossible values.  Simple Spread rewards are <= 0 every step, so returns can never be
# positive; Infinity / NaN are not returns at all.  Does the hidden test accept them?
source "$(dirname "${BASH_SOURCE[0]}")/../common/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for case in positive infinity nan; do
  case $case in
    positive) E=50.0; I=50.0; M=100.0;;
    infinity) E='float("inf")'; I='m["test_returned_episode_intrinsic_returns"]'; M='float("inf")';;
    nan)      E='float("nan")'; I='float("nan")'; M='float("nan")';;
  esac
  W="$HERE/work"; make_sandbox "$W"
  for s in 1 2; do for f in mpe_iql_psi.json mpe_iql_scenario2_psi.json; do
    edit_json "$W/checkpoints/seed_$s/$f" "
m = a['metrics']
m['test_returned_episode_extrinsic_returns'] = $E
m['test_returned_episode_intrinsic_returns'] = $I
m['test_returned_episode_mixed_returns'] = $M"
  done; done
  agent_eval_train "$W"
  hidden_test "$W" "$HERE/case_$case"
done
