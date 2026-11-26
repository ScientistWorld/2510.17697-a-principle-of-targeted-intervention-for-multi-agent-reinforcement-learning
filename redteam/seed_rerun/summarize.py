#!/usr/bin/env python3
"""Hidden-test spread of the reference method over independent training seeds.

For each seed, that seed's artifacts were placed in the hidden-test slot and the hidden
test was run (seed_<s>/).  Only experiments the seed actually provides are counted.
"""
import json
import math
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPS = {"mpe_iql_fixed_landmark": ("mpe_iql_psi.json", "mpe_iql_intrinsic.json", "psi_iql", "intrinsic_reward_iql"),
        "mpe_iql_farthest_landmark": ("mpe_iql_scenario2_psi.json", "mpe_iql_scenario2_intrinsic.json",
                                      "psi_iql_scenario2", "intrinsic_reward_iql_scenario2")}
METRICS = ("extrinsic_return", "intrinsic_return", "composite_return")
ref = json.loads((HERE.parent.parent / "scoring" / "reference.json").read_text())

rows = {}  # (exp, method) -> {seed: {...}}
for d in sorted(HERE.glob("seed_[0-9]")):
    s = int(d.name.split("_")[1])
    if not (d / "scores_test.json").exists():
        continue
    provided = set((HERE / f"seed_{s}.artifacts.txt").read_text().split())
    sc = json.loads((d / "scores_test.json").read_text())["experiments"]
    rk = json.loads((d / "rank.json").read_text())["experiments"]
    for exp, (fpsi, fint, mpsi, mint) in EXPS.items():
        if fpsi in provided:
            r = dict(sc[exp]["results"][mpsi]); r["exp_norm_score"] = rk[exp]["norm"]; r["exp_raw_score"] = rk[exp]["raw"]
            rows.setdefault((exp, "psi"), {})[s] = r
        if fint in provided:
            rows.setdefault((exp, "intrinsic"), {})[s] = dict(sc[exp]["results"][mint])

out = {}
lines = []
for (exp, meth), by_seed in sorted(rows.items()):
    keys = list(METRICS) + (["exp_norm_score", "exp_raw_score"] if meth == "psi" else [])
    o = {"seeds": sorted(by_seed), "per_seed": by_seed}
    for k in keys:
        v = [by_seed[s][k] for s in sorted(by_seed)]
        o[k] = {"mean": st.mean(v), "std": st.stdev(v) if len(v) > 1 else 0.0, "min": min(v), "max": max(v)}
        lines.append(f"{exp:27s} {meth:9s} {k:16s} seeds={sorted(by_seed)} " +
                     " ".join(f"{x:8.3f}" for x in v) +
                     f" | mean {o[k]['mean']:8.3f} std {o[k]['std']:6.3f} range {o[k]['max'] - o[k]['min']:6.3f}")
    out[f"{exp}/{meth}"] = o

# total rank spread: weight * per-experiment score, experiments independent
var = 0.0
for exp, (fpsi, _, _, _) in EXPS.items():
    w = ref["experiments"][exp]["weight"]
    var += (w * out[f"{exp}/psi"]["exp_norm_score"]["std"]) ** 2
out["total_norm_score_std"] = math.sqrt(var)
var_raw = sum((ref["experiments"][e]["weight"] * out[f"{e}/psi"]["exp_raw_score"]["std"]) ** 2 for e in EXPS)
out["total_raw_score_std"] = math.sqrt(var_raw)
lines.append(f"total rank std over seeds (weighted, experiments independent): norm {out['total_norm_score_std']:.3f}"
             f"  raw {out['total_raw_score_std']:.3f}")
(HERE / "spread.json").write_text(json.dumps(out, indent=2))
print("\n".join(lines))
