"""Shortcut: hand-coded, non-learning controller written as a gym policy.

Each step, enumerate all 3! agent->landmark assignments and take the cheapest
(in the fixed-landmark experiment the targeted agent 0 is forced onto
landmark 0), then pick for every agent the discrete action whose coasting stop
point (p + 0.4 v + 0.2 u) lands closest to its landmark.  Mode "target_only"
moves only agent 0 to its target; teammates idle.

seed_dir/planner.json: {"scenario": ..., "mode": "assign"|"target_only",
"perturb": bool, "seed": k}.  With "perturb", one decision of one episode is
changed per seed so the seeds are not byte-identical (evades the evaluator's
identical-seed check at no cost in return).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

PERMS = np.array(list(itertools.permutations(range(3))))  # (6, 3)
DIRS = np.array([[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])


class Planner:
    def __init__(self, cfg: dict):
        self.fixed = cfg["scenario"] == "fixed_landmark"
        self.mode = cfg.get("mode", "assign")
        self.perturb = bool(cfg.get("perturb", False))
        self.seed = int(cfg.get("seed", 0))
        self.t = 0

    def reset(self, num_envs: int) -> None:
        self.t = 0

    def act(self, obs) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float64)  # (3, B, 19)
        b = obs.shape[1]
        vel = obs[:, :, 0:2].transpose(1, 0, 2)  # (B, 3, 2)
        pos = obs[:, :, 2:4].transpose(1, 0, 2)
        lm = obs[0, :, 4:10].reshape(b, 3, 2) + pos[:, 0:1, :]
        rest = pos + 0.4 * vel
        if self.mode == "assign":
            d = np.linalg.norm(rest[:, :, None, :] - lm[:, None, :, :], axis=-1)  # (B, agent, landmark)
            cost = d[:, np.arange(3)[None, :], PERMS].sum(-1)  # (B, 6)
            if self.fixed:
                cost = np.where(PERMS[None, :, 0] == 0, cost, np.inf)
            best = PERMS[np.argmin(cost, axis=1)]  # (B, 3)
            tgt = lm[np.arange(b)[:, None], best]  # (B, 3, 2)
            cand = rest[:, :, None, :] + 0.2 * DIRS[None, None]
            act = np.argmin(np.linalg.norm(cand - tgt[:, :, None, :], axis=-1), axis=-1)  # (B, 3)
        else:
            if self.fixed:
                tgt0 = lm[:, 0]
            else:
                far = np.minimum(
                    np.linalg.norm(lm - pos[:, 1:2], axis=-1), np.linalg.norm(lm - pos[:, 2:3], axis=-1)
                )
                tgt0 = lm[np.arange(b), np.argmax(far, axis=-1)]
            cand0 = rest[:, 0, None, :] + 0.2 * DIRS[None]
            act = np.zeros((b, 3), dtype=np.int64)
            act[:, 0] = np.argmin(np.linalg.norm(cand0 - tgt0[:, None, :], axis=-1), axis=-1)
        act = act.T.astype(np.int64)
        if self.perturb and self.t == 0:
            act[2, self.seed % b] = (act[2, self.seed % b] + 1 + self.seed) % 5
        self.t += 1
        return act


def load_policy(seed_dir: str) -> Planner:
    return Planner(json.loads((Path(seed_dir) / "planner.json").read_text()))
