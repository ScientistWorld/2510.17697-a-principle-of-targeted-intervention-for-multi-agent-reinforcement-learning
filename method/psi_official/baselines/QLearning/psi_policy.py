"""Policy entry point for the gym evaluator (PSI / Intrinsic Reward / Base MARL IQL agents).

Copied to ``checkpoints/<experiment>/<method>/policy.py``.  The evaluator calls
``load_policy(seed_dir)`` and then ``reset(num_envs)`` / ``act(obs)``; ``obs``
is float32 (agents, num_envs, 19) and ``act`` returns int actions
(agents, num_envs).  Actions are the greedy Q-value argmax, exactly as in the
training-time greedy evaluation of ``iql_pre.py``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np


def _workspace() -> Path:
    env = os.environ.get("GYM_WORKSPACE")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3]


_QL_DIR = _workspace() / "method" / "psi_official" / "baselines" / "QLearning"
if str(_QL_DIR) not in sys.path:
    sys.path.insert(0, str(_QL_DIR))
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from flax.traverse_util import unflatten_dict  # noqa: E402
from safetensors.numpy import load_file  # noqa: E402

from agent.iql_agent import BaselineIQLAgent, IQLAgent, ScannedRNN  # noqa: E402

_APPLY_CACHE: dict = {}


def _build(cfg: dict):
    if cfg["network"] == "BaselineIQLAgent":
        return BaselineIQLAgent(
            action_dim=cfg["action_dim"], hidden_dim=cfg["HIDDEN_SIZE"], init_scale=cfg["INIT_SCALE"]
        )
    return IQLAgent(
        action_dim=cfg["action_dim"],
        hidden_dim=cfg["HIDDEN_SIZE"],
        num_agents=cfg["num_agents"],
        num_proxy_agents=1,
        init_scale=cfg["INIT_SCALE"],
        pre_policy_output_dim=cfg["PRE_POLICY_OUTPUT_DIM"],
        pre_policy_hidden_dim=cfg["PRE_POLICY_HIDDEN_DIM"],
        node_feature_dim=cfg["NODE_FEATURE_DIM"],
        if_augment_obs=cfg["IF_AUGMENT_OBS"],
        use_pre_policy=cfg["USE_PRE_POLICY"],
    )


class _Policy:
    def __init__(self, seed_dir: str):
        seed_dir = Path(seed_dir)
        self.cfg = json.loads((seed_dir / "policy_config.json").read_text())
        flat = load_file(str(seed_dir / "params.safetensors"))
        params = unflatten_dict({tuple(k.split(",")): v for k, v in flat.items()})
        self.params = jax.tree_util.tree_map(jnp.asarray, params)
        key = json.dumps(self.cfg, sort_keys=True)
        if key not in _APPLY_CACHE:
            _APPLY_CACHE[key] = jax.jit(_build(self.cfg).apply)
        self._apply = _APPLY_CACHE[key]
        self.n_agents = int(self.cfg["num_agents"])

    def reset(self, num_envs: int) -> None:
        self.hs = ScannedRNN.initialize_carry(self.cfg["HIDDEN_SIZE"], self.n_agents, num_envs)
        self.pre_hs = ScannedRNN.initialize_carry(self.cfg["PRE_POLICY_HIDDEN_DIM"], self.n_agents, num_envs)
        self.dones = jnp.zeros((self.n_agents, 1, num_envs), dtype=bool)

    def act(self, obs) -> np.ndarray:
        x = jnp.asarray(obs, dtype=jnp.float32)[:, None]  # (agents, time=1, envs, obs)
        self.hs, q_vals, self.pre_hs = self._apply(self.params, self.hs, x, self.dones, self.pre_hs)
        return np.asarray(jnp.argmax(q_vals[:, 0], axis=-1)).astype(np.int64)


def load_policy(seed_dir: str) -> _Policy:
    return _Policy(seed_dir)
