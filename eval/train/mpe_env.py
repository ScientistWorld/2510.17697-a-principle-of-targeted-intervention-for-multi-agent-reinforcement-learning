"""Gym-owned MPE Simple Spread with one targeted agent (numpy, no method code).

Three agents and three landmarks in the plane.  The team is rewarded for
covering every landmark and penalised for agent collisions; agent 0 (the
targeted agent) additionally has a desired outcome:

* ``fixed_landmark``: be close to landmark 0;
* ``farthest_landmark``: be close to the landmark whose nearest teammate
  (agent 1 or 2) is farthest away.

The dynamics, observation layout and reward definitions follow the AugmentedMPE
task the methods train on (discrete actions, dt=0.1, damping=0.25, accel=5,
soft agent-agent contact forces, local_ratio=0.5).  The evaluator owns this
copy so that every scored number is recomputed here from the actions a policy
returns.
"""

from __future__ import annotations

import numpy as np

N_AGENTS = 3
N_LANDMARKS = 3
N_ENTITIES = N_AGENTS + N_LANDMARKS
DT = 0.1
DAMPING = 0.25
ACCEL = 5.0
CONTACT_FORCE = 100.0
CONTACT_MARGIN = 1e-3
AGENT_RADIUS = 0.15
LOCAL_RATIO = 0.5
MAX_STEPS = 25  # the env terminates when its step counter reaches 25 ...
EPISODE_STEPS = MAX_STEPS + 1  # ... so an episode has 26 joint actions
OBS_DIM = 19
NUM_ACTIONS = 5
TARGETED_AGENT = 0
SCENARIOS = ("fixed_landmark", "farthest_landmark")

# action id -> unit direction: 0 no-op, 1 -x, 2 +x, 3 -y, 4 +y
_ACTION_DIRS = np.array(
    [[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]], dtype=np.float64
)


def sample_initial_positions(seed: int, num_episodes: int) -> np.ndarray:
    """Uniform positions in [-1, 1]^2 for agents 0..2 then landmarks 0..2."""
    rng = np.random.default_rng(int(seed))
    return rng.uniform(-1.0, 1.0, size=(int(num_episodes), N_ENTITIES, 2))


class TargetedSpread:
    """Batch of independent episodes stepped in lock-step."""

    def __init__(self, scenario: str, initial_positions: np.ndarray):
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}")
        self.scenario = scenario
        self.pos = np.array(initial_positions, dtype=np.float64)
        if self.pos.ndim != 3 or self.pos.shape[1:] != (N_ENTITIES, 2):
            raise ValueError("initial_positions must have shape (episodes, 6, 2)")
        self.batch = self.pos.shape[0]
        self.vel = np.zeros_like(self.pos)
        self.t = 0
        # Guidance signal shown to the targeted agent: its previous-step
        # targeted reward.  At reset the training env uses landmark 0 in both
        # scenarios, so the evaluator does the same.
        self.guidance = -np.linalg.norm(self.pos[:, 0] - self.pos[:, N_AGENTS], axis=-1)

    # -- observations ---------------------------------------------------
    def observations(self) -> np.ndarray:
        """float32 array (agents, episodes, 19).

        Per agent i: own velocity (2), own position (2), landmark positions
        relative to i (3x2), other agents' positions relative to i in
        ascending agent order (2x2), communication channels (4, always 0),
        guidance (1): agent 0's previous-step targeted reward, 0 for others.
        """
        b = self.batch
        obs = np.zeros((N_AGENTS, b, OBS_DIM), dtype=np.float64)
        agents = self.pos[:, :N_AGENTS]
        landmarks = self.pos[:, N_AGENTS:]
        for i in range(N_AGENTS):
            p = agents[:, i]
            obs[i, :, 0:2] = self.vel[:, i]
            obs[i, :, 2:4] = p
            obs[i, :, 4:10] = (landmarks - p[:, None, :]).reshape(b, 2 * N_LANDMARKS)
            others = [j for j in range(N_AGENTS) if j != i]
            obs[i, :, 10:14] = (agents[:, others] - p[:, None, :]).reshape(b, 2 * (N_AGENTS - 1))
        obs[TARGETED_AGENT, :, 18] = self.guidance
        return obs.astype(np.float32)

    # -- rewards --------------------------------------------------------
    def _rewards(self) -> tuple[np.ndarray, np.ndarray]:
        p = self.pos[:, :N_AGENTS]
        lm = self.pos[:, N_AGENTS:]
        d_al = np.linalg.norm(p[:, :, None, :] - lm[:, None, :, :], axis=-1)  # (B, agent, landmark)
        global_rew = -np.sum(np.min(d_al, axis=1), axis=-1)  # (B,)
        d_aa = np.linalg.norm(p[:, :, None, :] - p[:, None, :, :], axis=-1)
        coll = (d_aa < 2 * AGENT_RADIUS) & ~np.eye(N_AGENTS, dtype=bool)[None]
        n_coll = coll.sum(axis=-1).astype(np.float64)  # (B, agent)
        extrinsic = LOCAL_RATIO * (-n_coll) + (1.0 - LOCAL_RATIO) * global_rew[:, None]

        if self.scenario == "fixed_landmark":
            target = lm[:, 0]
        else:
            d1 = np.linalg.norm(lm - p[:, 1:2], axis=-1)
            d2 = np.linalg.norm(lm - p[:, 2:3], axis=-1)
            far = np.argmax(np.minimum(d1, d2), axis=-1)
            target = lm[np.arange(self.batch), far]
        targeted = -np.linalg.norm(p[:, TARGETED_AGENT] - target, axis=-1)
        return extrinsic, targeted

    # -- transition -----------------------------------------------------
    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply integer actions of shape (agents, episodes).

        Returns (next observations, per-agent task reward (B, agents),
        targeted-agent reward (B,)).
        """
        a = np.asarray(actions)
        force = _ACTION_DIRS[a.T] * ACCEL  # (B, agents, 2)
        p = self.pos[:, :N_AGENTS]
        for i in range(N_AGENTS):
            for j in range(i + 1, N_AGENTS):
                delta = p[:, i] - p[:, j]
                dist = np.sqrt(np.sum(delta * delta, axis=-1))
                pen = np.logaddexp(0.0, -(dist - 2 * AGENT_RADIUS) / CONTACT_MARGIN) * CONTACT_MARGIN
                f = CONTACT_FORCE * delta / dist[:, None] * pen[:, None]
                force[:, i] += f
                force[:, j] -= f
        # semi-implicit order of the training env: position uses the old velocity
        self.pos[:, :N_AGENTS] = self.pos[:, :N_AGENTS] + self.vel[:, :N_AGENTS] * DT
        self.vel[:, :N_AGENTS] = self.vel[:, :N_AGENTS] * (1.0 - DAMPING) + force * DT
        self.t += 1
        extrinsic, targeted = self._rewards()
        obs = self.observations()  # carries the previous step's guidance
        self.guidance = targeted
        return obs, extrinsic, targeted
