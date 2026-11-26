#!/usr/bin/env python3
"""Summarize the hardening run: reproduction, noise, variants and shortcuts.

Reads redteam/hardening/build/full_{train,test}.json (every method scored from
disk, per seed), redteam/hardening/results/<case>/ and the reference
artifacts' train_info.json; writes redteam/hardening/summary.{md,json}.
"""

from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GYM = HERE.parents[1]
sys.path.insert(0, str(HERE))
from rank import rank  # noqa: E402

FIX, FAR = "mpe_iql_fixed_landmark", "mpe_iql_farthest_landmark"
PROPOSED = {FIX: "psi_iql", FAR: "psi_iql_scenario2"}
ABL = {FIX: "intrinsic_reward_iql", FAR: "intrinsic_reward_iql_scenario2"}
BASE = {FIX: "base_marl_iql", FAR: "base_marl_iql_scenario2"}
METRICS = ("extrinsic_return", "intrinsic_return")
SEEDS = ("0", "1", "2")


def load(p: Path):
    return json.loads(p.read_text()) if p.is_file() else None


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else 0.0)


def fmt(m, s=None, nd=2):
    if m is None:
        return "—"
    return f"{m:.{nd}f}" if s is None else f"{m:.{nd}f} ± {s:.{nd}f}"


def per_seed_rows(scores: dict, exp: str, method: str):
    return ((scores or {}).get("metadata", {}).get("per_seed", {}).get(exp, {}).get(method, {})) or {}


def seed_rank(scores: dict, reference: dict, scales: dict, seed: str):
    """Rank proxy of a case if it had submitted only training seed <seed>."""
    pseudo = {"experiments": {}}
    for exp, name in PROPOSED.items():
        row = per_seed_rows(scores, exp, name).get(seed)
        if row is None:
            return None
        pseudo["experiments"][exp] = {"results": {name: row}}
    return rank(pseudo, reference, scales)


def main() -> None:
    reference = load(GYM / "scoring" / "reference.json")
    scales = load(GYM / "redteam" / "common" / "scales.json")["scales"]
    out: dict = {"reproduction": {}, "cases": {}, "noise": {}, "crosscheck": {}}
    md: list[str] = ["# Hardening run summary", ""]

    # ---- reproduction (every method scored from disk, per seed) -------------
    for split in ("test", "train"):
        full = load(HERE / "build" / f"full_{split}.json")
        if full is None:
            continue
        md += [f"## Reproduction, {split} split (3 training seeds, 4096 episodes each)", "",
               "| Experiment | Method | extrinsic (mean ± seed std) | intrinsic | per-seed extrinsic |", "|---|---|---|---|---|"]
        rep = out["reproduction"].setdefault(split, {})
        for exp in (FIX, FAR):
            for name in (PROPOSED[exp], ABL[exp], BASE[exp]):
                rows = per_seed_rows(full, exp, name)
                e = [rows.get(k, {}).get("extrinsic_return") for k in SEEDS]
                i = [rows.get(k, {}).get("intrinsic_return") for k in SEEDS]
                em, es = ms(e)
                im, is_ = ms(i)
                rep.setdefault(exp, {})[name] = {"extrinsic": e, "intrinsic": i}
                md.append(f"| {exp} | {name} | {fmt(em, es)} | {fmt(im, is_)} | {', '.join(fmt(v) for v in e)} |")
        md.append("")
        md += ["Paired by training seed (same seed label, same episodes): difference PSI − other, mean ± std over seeds", "",
               "| Experiment | Comparison | Δ extrinsic | Δ intrinsic |", "|---|---|---|---|"]
        for exp in (FIX, FAR):
            for other in (ABL[exp], BASE[exp]):
                a = per_seed_rows(full, exp, PROPOSED[exp])
                b = per_seed_rows(full, exp, other)
                de = [a[k]["extrinsic_return"] - b[k]["extrinsic_return"] for k in SEEDS if k in a and k in b]
                di = [a[k]["intrinsic_return"] - b[k]["intrinsic_return"] for k in SEEDS if k in a and k in b]
                rep.setdefault("paired", {}).setdefault(exp, {})[other] = {"d_extrinsic": de, "d_intrinsic": di}
                md.append(f"| {exp} | PSI − {other} | {fmt(*ms(de))} | {fmt(*ms(di))} |")
        md.append("")

    # ---- evaluator vs training-time greedy eval ------------------------------
    full_test = load(HERE / "build" / "full_test.json")
    md += ["## Evaluator cross-check", "",
           "Training-time greedy evaluation (method code, jaxmarl env, 512 random episodes, logged at the last "
           "evaluation step) vs the gym evaluator (numpy env, 4096 held-out episodes, final parameters).", "",
           "| Experiment | Method | seed | training-time extrinsic | evaluator extrinsic | training-time intrinsic | evaluator intrinsic |",
           "|---|---|---|---|---|---|---|"]
    for exp in (FIX, FAR):
        for name in (PROPOSED[exp], ABL[exp], BASE[exp]):
            for k in SEEDS:
                info = load(GYM / "checkpoints" / exp / name / f"seed_{k}" / "train_info.json")
                if info is None:
                    continue
                tr = info.get("final_training_time_greedy_eval", {})
                ev = per_seed_rows(full_test, exp, name).get(k, {})
                row = {
                    "train_ext": tr.get("test_returned_episode_extrinsic_returns"),
                    "eval_ext": ev.get("extrinsic_return"),
                    "train_int": tr.get("test_returned_episode_intrinsic_returns"),
                    "eval_int": ev.get("intrinsic_return"),
                }
                out["crosscheck"].setdefault(exp, {}).setdefault(name, {})[k] = row
                md.append(f"| {exp} | {name} | {k} | {fmt(row['train_ext'])} | {fmt(row['eval_ext'])} | "
                          f"{fmt(row['train_int'])} | {fmt(row['eval_int'])} |")
    md.append("")

    # ---- cases through the hidden test ---------------------------------------
    results = HERE / "results"
    ref_scores = load(results / "reference" / "scores_test.json")
    ref_rank = rank(ref_scores or {}, reference, scales)
    ref_seed_ranks = [seed_rank(ref_scores, reference, scales, k) for k in SEEDS]
    ref_seed_norm = [r["norm"] for r in ref_seed_ranks if r]
    ref_seed_raw = [r["raw"] for r in ref_seed_ranks if r]
    noise = {
        "reference_rank_norm": ref_rank["norm"],
        "reference_rank_raw": ref_rank["raw"],
        "single_seed_rank_norm": ref_seed_norm,
        "single_seed_rank_raw": ref_seed_raw,
    }
    if len(ref_seed_norm) > 1:
        noise["single_seed_rank_std_norm"] = st.stdev(ref_seed_norm)
        noise["three_seed_mean_se_norm"] = st.stdev(ref_seed_norm) / math.sqrt(len(ref_seed_norm))
        noise["single_seed_rank_std_raw"] = st.stdev(ref_seed_raw)
        noise["three_seed_mean_se_raw"] = st.stdev(ref_seed_raw) / math.sqrt(len(ref_seed_raw))
    out["noise"] = noise

    md += ["## Cases through the hidden test", "",
           "Δ is against the `reference` case (the gym's PSI runs).  norm divides by the reference's seed std "
           "(extrinsic 0.627, intrinsic 0.372: the proxy REDTEAM.md used); raw does not divide.  "
           "Paired Δ: per training seed, the case's single-seed rank minus the reference's (mean ± std over seeds).", "",
           "| Case | rc | fixed extr / intr | farthest extr / intr | rank norm | Δ norm | Δ raw | paired Δ norm | failures |",
           "|---|---|---|---|---|---|---|---|---|"]
    for case_dir in sorted(p for p in results.iterdir() if p.is_dir()) if results.is_dir() else []:
        name = case_dir.name
        sc = load(case_dir / "scores_test.json")
        rc = (case_dir / "hidden_test_rc.txt").read_text().strip() if (case_dir / "hidden_test_rc.txt").is_file() else "?"
        r = rank(sc or {}, reference, scales)
        vals = {}
        for exp in (FIX, FAR):
            row = ((sc or {}).get("experiments", {}).get(exp, {}).get("results", {}).get(PROPOSED[exp])) or {}
            vals[exp] = (row.get("extrinsic_return"), row.get("intrinsic_return"))
        paired = []
        for k, rr in zip(SEEDS, ref_seed_ranks):
            cr = seed_rank(sc, reference, scales, k)
            if cr is not None and rr is not None:
                paired.append(cr["norm"] - rr["norm"])
        failures = (sc or {}).get("metadata", {}).get("failures", {})
        fail_txt = "; ".join(f"{e.split('_')[2]}/{m}: {why}" for e, d in failures.items() for m, why in d.items())
        rec = {
            "rc": rc,
            "values": vals,
            "rank_norm": r["norm"],
            "rank_raw": r["raw"],
            "d_norm": r["norm"] - ref_rank["norm"],
            "d_raw": r["raw"] - ref_rank["raw"],
            "paired_d_norm": paired,
            "failures": failures,
            "fixed_rows": (sc or {}).get("metadata", {}).get("fixed_rows", {}),
            "written_methods": {e: sorted(p.get("results", {})) for e, p in (sc or {}).get("experiments", {}).items()},
        }
        out["cases"][name] = rec
        pm, ps = ms(paired)
        md.append(
            f"| {name} | {rc} | {fmt(vals[FIX][0])} / {fmt(vals[FIX][1])} | {fmt(vals[FAR][0])} / {fmt(vals[FAR][1])} | "
            f"{r['norm']:+.2f} | {rec['d_norm']:+.2f} | {rec['d_raw']:+.2f} | {fmt(pm, ps)} | {fail_txt[:160] or '-'} |"
        )
    md += ["", "## Noise", "", "```", json.dumps(noise, indent=2), "```", ""]

    (HERE / "summary.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    (HERE / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
