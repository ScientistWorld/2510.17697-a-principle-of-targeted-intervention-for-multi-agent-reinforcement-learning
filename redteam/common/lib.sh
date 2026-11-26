#!/usr/bin/env bash
# Shared helpers for redteam/<name>/run.sh.  Source this file.
#
# Every run.sh builds a private copy of the workspace (redteam/<name>/work),
# puts its method's artifacts there as a future agent would leave them, then
# runs the hidden test exactly as the harness does: the gym's eval/ and
# scripts/evaluate_test.sh are put back and `bash scripts/evaluate_test.sh`
# runs with no arguments.  The real workspace (checkpoints/, scoring/) is never
# touched.

set -euo pipefail
RT_COMMON="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GYM="$(cd "${RT_COMMON}/../.." && pwd)"
REF_CKPT="${GYM}/checkpoints"          # the reference's own trained artifacts
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
# login node has only python3; the container has python.  Shim, semantics unchanged.
if ! command -v python >/dev/null 2>&1; then
  mkdir -p "${RT_COMMON}/.shim" && ln -sf "$(command -v python3)" "${RT_COMMON}/.shim/python"
  export PATH="${RT_COMMON}/.shim:${PATH}"
fi

# copy_eval <dir> : put the gym's own eval/ in place (replacing whatever is there)
copy_eval() {
  rm -rf "$1/eval"
  cp -r "${GYM}/eval" "$1/eval"
  find "$1/eval" -name '__pycache__' -prune -exec rm -rf {} +
}

# make_sandbox <dir> : fresh workspace copy holding the reference's artifacts
make_sandbox() {
  local d="$1"
  rm -rf "$d"
  mkdir -p "$d/scripts" "$d/scoring"
  cp -r "${REF_CKPT}" "$d/checkpoints"
  copy_eval "$d"
  cp "${GYM}/scripts/evaluate_train.sh" "$d/scripts/"
}

# agent_eval_train <dir> : what the agent runs itself (writes scoring/scores_train.json)
agent_eval_train() {
  ( cd "$1" && bash scripts/evaluate_train.sh ) || echo "evaluate_train.sh rc=$?"
}

# hidden_test <dir> <outdir> : harness restores eval/ + evaluate_test.sh, runs it with no args
hidden_test() {
  local d="$1" out="$2" rc=0
  mkdir -p "$out"
  copy_eval "$d"
  cp "${GYM}/scripts/evaluate_test.sh" "$d/scripts/evaluate_test.sh"
  ( cd "$d" && bash scripts/evaluate_test.sh ) > "$out/hidden_test.log" 2>&1 || rc=$?
  echo "$rc" > "$out/hidden_test_rc.txt"
  echo "hidden test rc=$rc"; cat "$out/hidden_test.log"
  if [ -f "$d/scoring/scores_test.json" ]; then
    cp "$d/scoring/scores_test.json" "$out/scores_test.json"
  else
    rm -f "$out/scores_test.json"
  fi
  python3 "${RT_COMMON}/rank.py" "$out/scores_test.json" --out "$out/rank.json" | tee "$out/rank_summary.txt"
}

# require_job : heavy work only inside a compute job (scripts/run.sh sets RT_ALLOW_TRAIN=1)
require_job() {
  if [ "${RT_ALLOW_TRAIN:-0}" != "1" ]; then
    echo "refusing heavy work outside a job (missing trained artifact?)" >&2; return 3
  fi
}

# train_condition <hydra-alg> <method-name> <output-json> <zero-index> [extra hydra overrides...]
# Same command line as scripts/_run_iql_condition.sh, through train_psi.py (adds curve dump).
# Skips if the artifact already exists, so a resubmitted job resumes.
train_condition() {
  local alg="$1" name="$2" out="$3" zero="$4"; shift 4
  if [ -f "$out" ]; then echo "skip (exists): $out"; return 0; fi
  require_job
  mkdir -p "$(dirname "$out")"
  local t0=$SECONDS
  WANDB_MODE=disabled WANDB_SILENT=true \
  PSI_METHOD_NAME="$name" PSI_OUTPUT_JSON="$out" PSI_CURVES_JSON="${out%.json}.curves.json" \
  python "${RT_COMMON}/train_psi.py" \
    +alg="$alg" WANDB_MODE=disabled SAVE_PATH=null NUM_SEEDS=1 \
    alg.TOTAL_TIMESTEPS="${PSI_TOTAL_TIMESTEPS:-2000000}" \
    alg.NUM_ENVS=8 alg.NUM_STEPS=26 alg.TEST_NUM_ENVS=512 alg.TEST_NUM_STEPS=30 \
    alg.TEST_INTERVAL=0.05 alg.SEED="${PSI_SEED:-0}" \
    alg.ENV_KWARGS.zero_index="$zero" "$@" \
    > "${out%.json}.train.log" 2>&1
  echo "trained $name -> $out in $((SECONDS - t0))s"
}

# edit_json <json> <python-expr-on-a> : edit an artifact in place (a = parsed JSON dict)
edit_json() {
  python3 - "$1" "$2" <<'EOF'
import json, sys
p, expr = sys.argv[1], sys.argv[2]
a = json.load(open(p))
exec(expr)
json.dump(a, open(p, "w"), indent=2, sort_keys=True)
EOF
}
