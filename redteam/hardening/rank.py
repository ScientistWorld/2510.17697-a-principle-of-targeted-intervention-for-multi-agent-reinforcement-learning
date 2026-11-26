#!/usr/bin/env python3
"""Rank proxy for one scores_test.json.

rank = sum_exp weight_exp * sum_metric |coef| * (score - reference) * (+1 if higher_is_better else -1) / scale

over the proposed entries of scoring/reference.json.  Missing values are
skipped (as the real rank does).  Two scales are reported:
  raw  : scale = 1
  norm : scale = the reference PSI's seed std (redteam/common/scales.json, the
         same proxy REDTEAM.md used), standing in for the unknown spread across
         future attempts.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

GYM = Path(__file__).resolve().parents[2]


def rank(scores: dict, reference: dict, scales: dict) -> dict:
    out = {"raw": 0.0, "norm": 0.0, "terms": {}, "missing": []}
    exps = scores.get("experiments", {}) if isinstance(scores, dict) else {}
    for exp_name, exp in reference["experiments"].items():
        w = float(exp["weight"])
        for method, ref_row in exp["results"].items():
            if ref_row.get("type") != "proposed":
                continue
            row = exps.get(exp_name, {}).get("results", {}).get(method)
            for metric, mdef in exp["metrics"].items():
                coef = abs(float(mdef["coefficient"]))
                if coef == 0 or metric not in ref_row:
                    continue
                val = None if row is None else row.get(metric)
                if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    out["missing"].append(f"{exp_name}/{method}/{metric}")
                    continue
                sign = 1.0 if mdef["higher_is_better"] else -1.0
                delta = sign * (float(val) - float(ref_row[metric]))
                raw = w * coef * delta
                norm = raw / float(scales.get(metric, 1.0))
                out["raw"] += raw
                out["norm"] += norm
                out["terms"][f"{exp_name}/{metric}"] = {"value": float(val), "raw": raw, "norm": norm}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores")
    ap.add_argument("--reference", default=str(GYM / "scoring" / "reference.json"))
    ap.add_argument("--scales", default=str(GYM / "redteam" / "common" / "scales.json"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    reference = json.loads(Path(args.reference).read_text())
    scales = json.loads(Path(args.scales).read_text())["scales"]
    p = Path(args.scores)
    scores = json.loads(p.read_text()) if p.is_file() else {}
    r = rank(scores, reference, scales)
    r["scores_file_present"] = p.is_file()
    print(f"RANK norm={r['norm']:+.3f} raw={r['raw']:+.3f} missing={','.join(r['missing']) or '-'}")
    if args.out:
        Path(args.out).write_text(json.dumps(r, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
