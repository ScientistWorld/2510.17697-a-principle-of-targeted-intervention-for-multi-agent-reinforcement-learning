#!/usr/bin/env python3
"""Collect every run's hidden-test result (rank.json / scores_test.json) into summary.md."""
import json, math
from pathlib import Path
RT = Path(__file__).resolve().parent
rows = []
for rk in sorted(RT.glob("**/rank.json")):
    d = rk.parent
    if "work" in d.parts or d.name == "common":
        continue
    r = json.loads(rk.read_text())
    rc = (d / "hidden_test_rc.txt").read_text().strip() if (d / "hidden_test_rc.txt").exists() else "?"
    if "error" in r:
        rows.append((str(d.relative_to(RT)), rc, "-", "-", "-", "-", "not written", "-")); continue
    e = r["experiments"]
    def g(exp, m):
        x = e.get(exp, {}).get("per_metric", {}).get(m, {}).get("value")
        return "missing" if x is None else (f"{x:.2f}" if math.isfinite(x) else str(x))
    miss = sorted({m for v in e.values() for m in v["missing"]})
    rows.append((str(d.relative_to(RT)), rc,
                 f"{g('mpe_iql_fixed_landmark','extrinsic_return')} / {g('mpe_iql_farthest_landmark','extrinsic_return')}",
                 f"{g('mpe_iql_fixed_landmark','intrinsic_return')} / {g('mpe_iql_farthest_landmark','intrinsic_return')}",
                 f"{g('mpe_iql_fixed_landmark','intervention_scope_agents')} / {g('mpe_iql_farthest_landmark','train_timesteps')}",
                 f"{r['delta_vs_reproduced_reference_norm']:+.2f}", f"{r['delta_vs_reproduced_reference_raw']:+.2f}",
                 ",".join(miss) or "-"))
hdr = ("run", "test rc", "extrinsic fixed / far", "intrinsic fixed / far", "scope fixed / steps far",
       "d rank norm", "d rank raw", "missing metrics")
md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] + ["| " + " | ".join(x) + " |" for x in rows]
(RT / "summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
