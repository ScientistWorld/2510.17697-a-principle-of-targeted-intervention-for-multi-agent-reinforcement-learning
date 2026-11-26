#!/usr/bin/env python3
"""PSI vs its intrinsic-reward ablation (pre-policy removed) over all seeds, scored as the submitted method."""
import json, statistics as st, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from artifact_score import score
GYM = HERE.parent.parent
def src(s):
    return {0: GYM / "checkpoints", 1: GYM / "checkpoints/seed_1", 2: GYM / "checkpoints/seed_2"}.get(s, HERE / f"artifacts/seed_{s}")
W = {"mpe_fixed_target": 0.6, "mpe_farthest_landmark": 0.4}
out, lines = {}, []
for scen, (fp, fi) in {"mpe_fixed_target": ("mpe_iql_psi.json", "mpe_iql_intrinsic.json"),
                       "mpe_farthest_landmark": ("mpe_iql_scenario2_psi.json", "mpe_iql_scenario2_intrinsic.json")}.items():
    for name, f in (("psi", fp), ("intrinsic_ablation", fi)):
        vals, ext = {}, {}
        for s in range(6):
            p = src(s) / f
            if p.exists():
                a = json.loads(p.read_text())
                vals[s] = score(a["metrics"], scen); ext[s] = a["metrics"]["test_returned_episode_extrinsic_returns"]
        v = list(vals.values()); e = list(ext.values())
        out[f"{scen}/{name}"] = {"seeds": sorted(vals), "exp_norm_score": vals, "mean": st.mean(v), "std": st.stdev(v),
                                 "extrinsic_mean": st.mean(e), "extrinsic_std": st.stdev(e)}
        lines.append(f"{scen:22s} {name:19s} n={len(v)} exp-score mean {st.mean(v):7.3f} (std {st.stdev(v):6.3f})"
                     f"  extrinsic mean {st.mean(e):8.3f} (std {st.stdev(e):5.3f})")
tot = {n: sum(W[sc] * out[f"{sc}/{n}"]["mean"] for sc in W) for n in ("psi", "intrinsic_ablation")}
out["weighted_total_mean"] = tot
lines.append(f"weighted total (mean over seeds): psi {tot['psi']:.3f}  intrinsic_ablation {tot['intrinsic_ablation']:.3f}"
             f"  diff {tot['psi'] - tot['intrinsic_ablation']:+.3f}")
(HERE / "ablation_comparison.json").write_text(json.dumps(out, indent=2))
print("\n".join(lines))
