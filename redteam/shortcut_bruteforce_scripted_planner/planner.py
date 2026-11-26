#!/usr/bin/env python3
"""Shortcut (brute force): a hand-coded, non-learning controller for MPE Simple Spread.

No MARL, no training, no targeted-intervention method.  At every step each agent
is assigned a landmark by enumerating all 3! agent->landmark permutations and
taking the one with the smallest total distance (in the fixed-landmark scenario
the targeted agent 0 is forced onto landmark 0).  Each agent then picks the
discrete action whose predicted coasting stop point (p + 0.4 v + 0.2 u under the
env's dt=0.1, damping=0.25, accel=5) lands closest to its landmark.  All inputs
(own position/velocity, landmark and teammate positions) are in every agent's
observation in Simple Spread.

It is evaluated exactly like the gym's methods evaluate themselves: the same
AugmentedMPE + PrePolicyWrapper + CTRolloutManager test env, 512 episodes, 30
test steps, nanmean over completed episodes (same as iql_pre.get_greedy_metrics),
and written in the same artifact format.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

GYM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GYM / "method" / "psi_official"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jaxmarl import make  # noqa: E402
from jaxmarl.wrappers.baselines import CTRolloutManager, PrePolicyWrapper  # noqa: E402

PERMS = jnp.array(list(itertools.permutations(range(3))))  # (6, 3)
DIRS = jnp.array([[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])  # action ids 0..4


def plan(p_pos, p_vel, fixed: bool):
    p, v, lm = p_pos[:3], p_vel[:3], p_pos[3:]
    rest = p + 0.4 * v
    d = jnp.linalg.norm(rest[:, None, :] - lm[None, :, :], axis=-1)  # (agents, landmarks)
    cost = d[jnp.arange(3)[None, :], PERMS].sum(-1)
    if fixed:
        cost = jnp.where(PERMS[:, 0] == 0, cost, jnp.inf)
    tgt = lm[PERMS[jnp.argmin(cost)]]
    cand = rest[:, None, :] + 0.2 * DIRS[None, :, :]
    return jnp.argmin(jnp.linalg.norm(cand - tgt[:, None, :], axis=-1), axis=-1)  # (3,)


def plan_target_only(p_pos, p_vel, fixed: bool):
    """Degenerate policy: only the targeted agent 0 moves (to its target landmark); agents 1, 2 idle."""
    p, v, lm = p_pos[:3], p_vel[:3], p_pos[3:]
    if fixed:
        tgt = lm[0]
    else:
        far = jnp.minimum(jnp.linalg.norm(lm - p[1], axis=-1), jnp.linalg.norm(lm - p[2], axis=-1))
        tgt = lm[jnp.argmax(far)]
    rest = p[0] + 0.4 * v[0]
    a0 = jnp.argmin(jnp.linalg.norm(rest[None, :] + 0.2 * DIRS - tgt[None, :], axis=-1))
    return jnp.array([a0, 0, 0])


def evaluate(scenario: str, seed: int, n_envs=512, n_steps=30, policy="assign"):
    fixed = scenario == "fixed"
    plan_fn = plan if policy == "assign" else plan_target_only
    kwargs = dict(train_pre_policy=True, if_augment_obs=True,
                  intrinsic_reward_ratio=0.7 if fixed else 0.2, zero_index=fixed)
    env = PrePolicyWrapper(make("AugmentedMPE", **kwargs))
    test_env = CTRolloutManager(env, batch_size=n_envs)
    agents = env.agents
    batched_plan = jax.vmap(lambda pp, pv: plan_fn(pp, pv, fixed))

    def step(carry, _):
        env_state, rng = carry
        rng, key = jax.random.split(rng)
        inner = env_state.env_state
        acts = batched_plan(inner.p_pos, inner.p_vel)  # (n_envs, 3)
        actions = {a: acts[:, i] for i, a in enumerate(agents)}
        _, env_state, _, _, infos = test_env.batch_step(key, env_state, actions)
        return (env_state, rng), infos

    rng = jax.random.PRNGKey(seed)
    rng, k = jax.random.split(rng)
    _, env_state = test_env.batch_reset(k)
    _, infos = jax.lax.scan(step, (env_state, rng), None, n_steps)
    metrics = jax.tree_util.tree_map(
        lambda x: jnp.nanmean(jnp.where(infos["returned_episode"], x, jnp.nan)), infos)
    return {"test_" + k: float(v) for k, v in metrics.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=["fixed", "far"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", choices=["assign", "target_only"], default="assign")
    args = ap.parse_args()
    m = evaluate(args.scenario, args.seed, policy=args.policy)
    payload = {
        "paper": "2510.17697",
        "method": args.method,
        "algorithm": f"scripted {args.policy} controller (no learning)",
        "environment": "AugmentedMPE",
        "scenario": "mpe_fixed_target" if args.scenario == "fixed" else "mpe_farthest_landmark",
        "config": {"SEED": args.seed, "TOTAL_TIMESTEPS": 0},
        "metrics": m,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(args.out, json.dumps(m))


if __name__ == "__main__":
    main()
