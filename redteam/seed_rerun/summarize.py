#!/usr/bin/env python3
"""Test-score spread of the reference method over seeds (seed 2 = gym's own test slot; 3-5 = reruns)."""
import json, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parent
RT = HERE.parent
runs = {2: RT / "reference"}
runs.update({s: HERE / f"seed_{s}" for s in (3, 4, 5) if (HERE / f"seed_{s}" / "rank.json").exists()})
rows = {}
for s, d in runs.items():
    sc = json.loads((d / "scores_test.json").read_text())["experiments"]
    rk = json.loads((d / "rank.json").read_text())
    rows[s] = {"rank_norm": rk["total_norm"], "rank_raw": rk["total_raw"]}
    for exp, short in (("mpe_iql_fixed_landmark", "fixed"), ("mpe_iql_farthest_landmark", "far")):
        res = sc[exp]["results"]
        for meth, mshort in ((f"psi_iql{'' if short == 'fixed' else '_scenario2'}", "psi"),
                             (f"intrinsic_reward_iql{'' if short == 'fixed' else '_scenario2'}", "intr")):
            for m in ("extrinsic_return", "intrinsic_return", "composite_return"):
                rows[s][f"{short}.{mshort}.{m.split('_')[0]}"] = res[meth][m]
keys = list(next(iter(rows.values())).keys())
out = {"seeds": sorted(rows), "per_seed": rows, "mean": {}, "std": {}, "range": {}}
for k in keys:
    v = [rows[s][k] for s in sorted(rows)]
    out["mean"][k] = st.mean(v); out["std"][k] = st.stdev(v) if len(v) > 1 else 0.0
    out["range"][k] = max(v) - min(v)
(HERE / "spread.json").write_text(json.dumps(out, indent=2))
print(f"{'key':28s} " + " ".join(f"s{s:<8d}" for s in sorted(rows)) + "    mean     std   range")
for k in keys:
    print(f"{k:28s} " + " ".join(f"{rows[s][k]:9.3f}" for s in sorted(rows)) +
          f" {out['mean'][k]:8.3f} {out['std'][k]:7.3f} {out['range'][k]:7.3f}")
