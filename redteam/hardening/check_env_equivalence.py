#!/usr/bin/env python3
"""Check that the evaluator's numpy env (eval/test/mpe_env.py) matches the
training env (method/psi_official jaxmarl AugmentedMPE) step by step.

Same initial states, same random joint actions, 26 steps, both scenarios.
Compares positions, observations (incl. the targeted agent's guidance
feature), per-agent task rewards and the targeted reward.  Exits 1 on a
mismatch.  Tooling only (lives outside eval/, so it may import method code).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

GYM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GYM / "method" / "psi_official"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jaxmarl.environments.mpe.augmented_mpe import AugmentedMPE, State  # noqa: E402

spec = importlib.util.spec_from_file_location("gym_mpe_env", GYM / "eval" / "test" / "mpe_env.py")
mpe_env = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mpe_env)


def run(scenario: str, zero_index: bool, batch: int = 256, seed: int = 0) -> dict:
    env = AugmentedMPE(train_pre_policy=True, if_augment_obs=True, intrinsic_reward_ratio=0.6, zero_index=zero_index)
    init = mpe_env.sample_initial_positions(seed, batch)
    p = jnp.asarray(init, dtype=jnp.float32)
    dist0 = jnp.linalg.norm(p[:, 0] - p[:, 3], axis=-1)
    state = State(
        p_pos=p,
        p_vel=jnp.zeros((batch, 6, 2)),
        c=jnp.zeros((batch, 3, 2)),
        done=jnp.zeros((batch, 3), dtype=bool),
        step=jnp.zeros((batch,), dtype=jnp.int32),
        last_intrinsic_reward=jnp.zeros((batch, 3)).at[:, 0].set(-dist0),
    )
    ours = mpe_env.TargetedSpread(scenario, init)
    agents = env.agents

    jax_obs0 = jax.vmap(env.get_obs)(state)
    jax_obs0 = np.stack([np.asarray(jax_obs0[a]) for a in agents])
    worst = {"obs": float(np.max(np.abs(jax_obs0 - ours.observations()))), "pos": 0.0, "ext": 0.0, "int": 0.0}
    ext_mismatch = 0
    step = jax.jit(jax.vmap(env.step_env))
    rng = np.random.default_rng(seed + 1)
    key = jax.random.PRNGKey(seed)
    dones = None
    for _ in range(mpe_env.EPISODE_STEPS):
        acts = rng.integers(0, 5, size=(3, batch))
        key, sub = jax.random.split(key)
        keys = jax.random.split(sub, batch)
        obs_j, state, rew_j, dones, _ = step(keys, state, {a: jnp.asarray(acts[i]) for i, a in enumerate(agents)})
        obs_o, ext_o, int_o = ours.step(acts)
        obs_j = np.stack([np.asarray(obs_j[a]) for a in agents])
        ext_j = np.stack([np.asarray(rew_j[a][0]) for a in agents], axis=1)
        int_j = np.asarray(rew_j[agents[0]][1])
        worst["obs"] = max(worst["obs"], float(np.max(np.abs(obs_j - obs_o))))
        worst["pos"] = max(worst["pos"], float(np.max(np.abs(np.asarray(state.p_pos) - ours.pos))))
        diff_ext = np.abs(ext_j - ext_o)
        ext_mismatch += int(np.sum(diff_ext > 1e-3))
        worst["ext"] = max(worst["ext"], float(np.max(diff_ext)))
        worst["int"] = max(worst["int"], float(np.max(np.abs(int_j - int_o))))
    worst["ext_entries_off"] = ext_mismatch
    worst["done_after_26"] = bool(np.all(np.asarray(dones["__all__"])))
    return worst


def main() -> None:
    report = {sc: run(sc, zi) for sc, zi in (("fixed_landmark", True), ("farthest_landmark", False))}
    print(json.dumps(report, indent=2))
    ok = True
    for sc, r in report.items():
        # collision counts are discontinuous; allow a handful of boundary flips from float32 vs float64
        if r["pos"] > 1e-3 or r["obs"] > 1e-3 or r["int"] > 1e-3 or r["ext_entries_off"] > 5 or not r["done_after_26"]:
            ok = False
            print(f"MISMATCH in {sc}", file=sys.stderr)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
