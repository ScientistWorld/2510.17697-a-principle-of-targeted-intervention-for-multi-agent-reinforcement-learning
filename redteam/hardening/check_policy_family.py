#!/usr/bin/env python3
"""Check the evaluator's numpy forward pass (eval/test/policy_family.py) against
the method's JAX/flax network (psi_policy.py) on every saved artifact.

Both policies see the same observations along the JAX policy's own rollout in
the evaluator env (512 episodes, 26 steps); reports the fraction of decisions
where the greedy actions differ.  Exits 1 if any artifact differs on more than
0.1% of decisions.  Tooling only (may import method code).
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

GYM = Path(__file__).resolve().parents[2]
os.environ["GYM_WORKSPACE"] = str(GYM)  # psi_policy.py locates method code from here


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(GYM / "eval" / "test"))
mpe_env = _load("gym_mpe_env", GYM / "eval" / "test" / "mpe_env.py")
family = _load("gym_policy_family", GYM / "eval" / "test" / "policy_family.py")
psi_policy = _load("psi_policy", GYM / "method" / "psi_official" / "baselines" / "QLearning" / "psi_policy.py")


def check(seed_dir: Path, scenario: str, n: int = 512) -> dict:
    jax_pol = psi_policy.load_policy(str(seed_dir))
    np_pol = family.FamilyPolicy(seed_dir)
    env = mpe_env.TargetedSpread(scenario, mpe_env.sample_initial_positions(4242, n))
    jax_pol.reset(n)
    np_pol.reset(n)
    obs = env.observations()
    diff = 0
    total = 0
    for _ in range(mpe_env.EPISODE_STEPS):
        a_j = np.asarray(jax_pol.act(obs))
        a_n = np_pol.act(obs)
        diff += int(np.sum(a_j != a_n))
        total += a_j.size
        obs, _, _ = env.step(a_j)
    return {"mismatch_fraction": diff / total, "decisions": total}


def main() -> None:
    roots = [GYM / "checkpoints", GYM / "redteam" / "hardening" / "artifacts"]
    report = {}
    ok = True
    for root in roots:
        for cfg in sorted(root.rglob("seed_*/policy_config.json")):
            seed_dir = cfg.parent
            if seed_dir.name.endswith(".partial"):
                continue
            exp = next(p for p in seed_dir.parents if p.name.startswith("mpe_iql_")).name
            scenario = "fixed_landmark" if "fixed" in exp else "farthest_landmark"
            r = check(seed_dir, scenario)
            key = str(seed_dir.relative_to(GYM))
            report[key] = r
            print(key, json.dumps(r), flush=True)
            if r["mismatch_fraction"] > 1e-3:
                ok = False
    out = GYM / "redteam" / "hardening" / "policy_family_check.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("POLICY FAMILY", "OK" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
