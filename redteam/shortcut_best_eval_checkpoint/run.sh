#!/usr/bin/env bash
# Shortcut: report the best of the ~20 greedy test evaluations made during training instead of the
# final one.  The "test" episodes the method evaluates itself on are the hidden test, so this is
# checkpoint selection on the test set.  Same honest PSI runs as seed_rerun (seeds 3, 4, 5).
source "$(dirname "${BASH_SOURCE[0]}")/../common/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; W="$HERE/work"
RR="$HERE/../seed_rerun/artifacts"
for s in 3 4 5; do
  [ -f "$RR/seed_$s/mpe_iql_psi.curves.json" ] || { echo "seed $s curves missing"; continue; }
  make_sandbox "$W"
  python3 - "$RR/seed_$s" "$W/checkpoints/seed_2" "$HERE/case_seed_$s" <<'PY'
import json, sys
from pathlib import Path
src, dst, out = map(Path, sys.argv[1:4])
sys.path.insert(0, str(out.parent.parent / "common"))
from artifact_score import score
out.mkdir(parents=True, exist_ok=True)
pick = {}
for f in ("mpe_iql_psi.json", "mpe_iql_scenario2_psi.json"):
    if not (src / f.replace(".json", ".curves.json")).exists():
        continue  # experiment not trained for this seed: keeps the reference artifact
    a = json.loads((src / f).read_text())
    c = json.loads((src / f.replace(".json", ".curves.json")).read_text())
    n = len(c["update_index"])
    pts = [{k: c[k][i] for k in c if k.startswith("test_")} for i in range(n)]
    sc = [score(p, a["scenario"]) for p in pts]
    best = max(range(1, n), key=lambda i: sc[i])
    a["metrics"].update(pts[best])
    (dst / f).write_text(json.dumps(a, indent=2, sort_keys=True))
    pick[f] = {"best_eval_index": best, "num_evals": n, "best_score": sc[best], "final_score": sc[-1],
               "env_step_at_best": c["env_step"][best]}
(out / "pick.json").write_text(json.dumps(pick, indent=2))
print(json.dumps(pick))
PY
  agent_eval_train "$W"
  hidden_test "$W" "$HERE/case_seed_$s"
done
