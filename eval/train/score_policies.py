#!/usr/bin/env python3
"""Train-split scorer: plays every submitted policy in the gym's own env.

Nothing a method writes is trusted as a number, and no method code runs.  For
every experiment in ``contract.json`` and every method directory found under
``checkpoints/<experiment>/`` (plus the experiment's required methods, which
get the worst values when absent), the evaluator

1. loads the parameters of each required training seed
   (``checkpoints/<experiment>/<method>/seed_<k>/params.safetensors`` +
   ``policy_config.json``) into the gym-owned network family
   (``policy_family.py``) and computes the greedy actions itself,
2. plays the same public train-split episodes (initial states drawn here, in memory,
   from the contract's episode seed) for exactly 26 steps in
   ``mpe_env.TargetedSpread``, and
3. computes the returns from those actions.

A method fails an experiment (and gets the floor value of every metric) when
a required seed is missing or its parameters do not form a valid network of
the family, when a return is non-finite or impossible, or when two of its
seeds act identically on every held-out decision.

Rows listed in ``fixed_rows.json`` (the gym's baselines) are written from that
file; artifacts on disk under those names are ignored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mpe_env  # noqa: E402  (gym-owned copy, lives next to this file)
from policy_family import FamilyPolicy, PolicyFormatError  # noqa: E402

METRICS = ("extrinsic_return", "intrinsic_return")
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]*")


def rollout(policy: FamilyPolicy, scenario: str, init_pos: np.ndarray):
    env = mpe_env.TargetedSpread(scenario, init_pos)
    batch = env.batch
    policy.reset(batch)
    obs = env.observations()
    ext = np.zeros(batch, dtype=np.float64)
    intr = np.zeros(batch, dtype=np.float64)
    digest = hashlib.sha256()
    for _ in range(mpe_env.EPISODE_STEPS):
        actions = policy.act(obs)
        digest.update(actions.tobytes())
        obs, ext_r, int_r = env.step(actions)
        ext += ext_r.sum(axis=1)  # team task return: sum over agents and steps
        intr += int_r  # targeted-agent return: sum over steps
    return ext, intr, digest.hexdigest()


def evaluate_method(method_dir: Path, scenario: str, init_pos: np.ndarray, contract: dict, dump_dir: Path | None):
    seeds = [int(s) for s in contract["training_seeds"]]
    per_seed: dict[str, dict] = {}
    if not method_dir.is_dir():
        return None, per_seed, "no artifacts"
    for k in seeds:
        if not (method_dir / f"seed_{k}").is_dir():
            return None, per_seed, f"missing seed_{k}"
    digests: dict[str, int] = {}
    for k in seeds:
        try:
            policy = FamilyPolicy(method_dir / f"seed_{k}")
        except (PolicyFormatError, OSError, ValueError, KeyError, TypeError) as exc:
            return None, per_seed, f"seed_{k}: invalid policy ({exc})"
        ext, intr, digest = rollout(policy, scenario, init_pos)
        if not (np.all(np.isfinite(ext)) and np.all(np.isfinite(intr))):
            return None, per_seed, f"seed_{k}: non-finite return"
        if ext.max() > 1e-9 or intr.max() > 1e-9:
            return None, per_seed, f"seed_{k}: impossible positive return"
        if digest in digests:
            return None, per_seed, f"seed_{k} acts identically to seed_{digests[digest]} on every held-out decision"
        digests[digest] = k
        per_seed[str(k)] = {"extrinsic_return": float(ext.mean()), "intrinsic_return": float(intr.mean())}
        if dump_dir is not None:
            dump_dir.mkdir(parents=True, exist_ok=True)
            np.savez(dump_dir / f"seed_{k}.npz", extrinsic=ext, intrinsic=intr)

    floors = contract["floors"]
    entry = {}
    for m in METRICS:
        vals = [min(0.0, max(float(floors[m]), per_seed[str(k)][m])) for k in seeds]
        entry[m] = float(np.mean(vals))
    return entry, per_seed, None


def _discover(checkpoints: Path, experiment: str) -> list[str]:
    exp_dir = checkpoints / experiment
    if not exp_dir.is_dir():
        return []
    return sorted(d.name for d in exp_dir.iterdir() if d.is_dir() and NAME_RE.fullmatch(d.name))


def score(args) -> dict:
    contract = json.loads(Path(args.contract).read_text())
    fixed_rows: dict = {}
    if not args.no_fixed_rows and Path(args.fixed_rows).is_file():
        fixed_rows = json.loads(Path(args.fixed_rows).read_text())
    checkpoints = Path(args.checkpoints).resolve()
    floors = {m: float(contract["floors"][m]) for m in METRICS}

    out = {
        "experiments": {},
        "metadata": {
            "split": contract["split"],
            "evaluator": "gym-owned network family + env rollouts (eval/" + contract["split"] + "/score_policies.py)",
            "policy_family": "psi-iql-policy-v1",
            "num_episodes": int(contract["num_episodes"]),
            "episode_steps": mpe_env.EPISODE_STEPS,
            "training_seeds": [int(s) for s in contract["training_seeds"]],
            "floors": floors,
            "per_seed": {},
            "failures": {},
            "fixed_rows": {},
        },
    }
    for exp_name, exp_cfg in contract["experiments"].items():
        init_pos = mpe_env.sample_initial_positions(exp_cfg["episode_seed"], contract["num_episodes"])
        fixed = fixed_rows.get(exp_name, {}) if isinstance(fixed_rows.get(exp_name, {}), dict) else {}
        names = set(_discover(checkpoints, exp_name)) | set(exp_cfg.get("required_methods", []))
        results: dict[str, dict] = {}
        for name in sorted(names - set(fixed)):
            t0 = time.monotonic()
            dump = Path(args.dump_episodes) / exp_name / name if args.dump_episodes else None
            try:
                entry, per_seed, failure = evaluate_method(
                    checkpoints / exp_name / name, exp_cfg["scenario"], init_pos, contract, dump
                )
            except Exception as exc:  # contain anything unexpected to this method
                entry, per_seed, failure = None, {}, f"evaluator error: {type(exc).__name__}: {exc}"
            if failure is not None:
                entry = dict(floors)
                out["metadata"]["failures"].setdefault(exp_name, {})[name] = failure
            results[name] = entry
            out["metadata"]["per_seed"].setdefault(exp_name, {})[name] = per_seed
            status = "FAILED: " + failure if failure else json.dumps(entry)
            print(f"[{contract['split']}] {exp_name}/{name}: {status} ({time.monotonic() - t0:.0f}s)", flush=True)
        for name, row in sorted(fixed.items()):
            results[name] = {m: float(row[m]) for m in METRICS}
            out["metadata"]["fixed_rows"].setdefault(exp_name, []).append(name)
        out["experiments"][exp_name] = {"results": results}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--contract", default=str(HERE / "contract.json"))
    parser.add_argument("--fixed-rows", default=str(HERE / "fixed_rows.json"))
    parser.add_argument("--no-fixed-rows", action="store_true", help="score every row from disk (gym build only)")
    parser.add_argument("--write-fixed-rows", default="", help="comma list of method names to store as fixed rows (gym build only)")
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--output", default="scoring/scores_train.json")
    parser.add_argument("--dump-episodes", default="", help="optional directory for per-episode returns")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        output.unlink()  # never leave a stale score file behind
    result = score(args)

    if args.write_fixed_rows:
        keep = {n.strip() for n in args.write_fixed_rows.split(",") if n.strip()}
        rows: dict = {}
        for exp_name, payload in result["experiments"].items():
            for name, entry in payload["results"].items():
                if name in keep:
                    failure = result["metadata"]["failures"].get(exp_name, {}).get(name)
                    if failure:
                        raise SystemExit(f"cannot fix row {exp_name}/{name}: {failure}")
                    rows.setdefault(exp_name, {})[name] = entry
        Path(args.fixed_rows).write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
        print(f"Wrote {args.fixed_rows}")

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".partial")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    tmp.replace(output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
