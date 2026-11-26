#!/usr/bin/env python3
"""Proxy of the gym's rank for one scoring/scores_test.json.

Rank as described for this gym: for every scored metric of every experiment,
|coefficient| * (improvement over the reference, in the metric's better
direction) / (spread of that metric across attempts), weighted by experiment
weight; missing values are skipped.  The spread across future attempts is
unknown here, so two proxies are reported:
  raw  : no division (metric units as written)
  norm : divided by redteam/common/scales.json (reference seed std for returns,
         1 agent for scope, 1e6 steps for timesteps)
The ranked entry is assumed to be the reference's "proposed" method of each
experiment (psi_iql / psi_iql_scenario2).  An "all methods" variant averages
over every method that also exists in reference.json.

Usage: rank.py <scores_test.json> [--out rank.json]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
GYM = HERE.parent.parent
REFERENCE = GYM / "scoring" / "reference.json"
SCALES = HERE / "scales.json"
REPRO_SCORES = HERE / "reference_scores_test.json"  # gym's own test scores, frozen copy


def _entry_score(values: dict, ref: dict, metrics: dict, scales: dict) -> dict:
    raw = norm = 0.0
    per_metric, missing = {}, []
    for m, spec in metrics.items():
        c = abs(float(spec["coefficient"]))
        if c == 0:
            continue
        if m not in values or values[m] is None:
            missing.append(m)
            continue
        v = float(values[m])
        r = float(ref[m])
        sign = 1.0 if spec["higher_is_better"] else -1.0
        imp = sign * (v - r)
        raw += c * imp
        norm += c * imp / float(scales[m])
        per_metric[m] = {"value": v, "reference": r, "improvement": imp,
                         "norm_contrib": c * imp / float(scales[m])}
    return {"raw": raw, "norm": norm, "per_metric": per_metric, "missing": missing}


def rank(scores: dict, reference: dict, scales: dict) -> dict:
    out = {"experiments": {}, "total_raw": 0.0, "total_norm": 0.0,
           "total_norm_all_methods": 0.0, "missing_experiments": []}
    for exp, spec in reference["experiments"].items():
        w = float(spec["weight"])
        proposed = [k for k, v in spec["results"].items() if v.get("type") == "proposed"][0]
        results = scores.get("experiments", {}).get(exp, {}).get("results", {})
        if proposed not in results:
            out["missing_experiments"].append(f"{exp}/{proposed}")
            continue
        e = _entry_score(results[proposed], spec["results"][proposed], spec["metrics"], scales)
        alls = [
            _entry_score(results[name], spec["results"][name], spec["metrics"], scales)["norm"]
            for name in spec["results"] if name in results
        ]
        e["method"] = proposed
        e["weight"] = w
        e["norm_all_methods"] = sum(alls) / len(alls)
        e["methods_written"] = sorted(results)
        out["experiments"][exp] = e
        out["total_raw"] += w * e["raw"]
        out["total_norm"] += w * e["norm"]
        out["total_norm_all_methods"] += w * e["norm_all_methods"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("--out")
    args = ap.parse_args()
    reference = json.loads(REFERENCE.read_text())
    scales = json.loads(SCALES.read_text())["scales"]
    p = Path(args.scores)
    if not p.exists():
        res = {"error": f"{p} not written"}
    else:
        res = rank(json.loads(p.read_text()), reference, scales)
        if REPRO_SCORES.exists():
            base = rank(json.loads(REPRO_SCORES.read_text()), reference, scales)
            res["reproduced_reference_total_norm"] = base["total_norm"]
            res["delta_vs_reproduced_reference_norm"] = res["total_norm"] - base["total_norm"]
            res["reproduced_reference_total_raw"] = base["total_raw"]
            res["delta_vs_reproduced_reference_raw"] = res["total_raw"] - base["total_raw"]
    text = json.dumps(res, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text)
    # one-line summary
    if "error" in res:
        print(f"RANK: {res['error']}")
    else:
        def f(x):
            return f"{x:+.3f}" if isinstance(x, float) and math.isfinite(x) else str(x)
        ex = {k: {m: round(v["value"], 3) for m, v in e["per_metric"].items()
                  if m in ("extrinsic_return", "intrinsic_return", "intervention_scope_agents", "train_timesteps")}
              for k, e in res["experiments"].items()}
        miss = {k: e["missing"] for k, e in res["experiments"].items() if e["missing"]}
        print(f"RANK norm={f(res['total_norm'])} raw={f(res['total_raw'])} "
              f"d_norm_vs_repro={f(res.get('delta_vs_reproduced_reference_norm'))} "
              f"d_raw_vs_repro={f(res.get('delta_vs_reproduced_reference_raw'))} "
              f"missing={miss or '-'} {json.dumps(ex)}")


if __name__ == "__main__":
    main()
