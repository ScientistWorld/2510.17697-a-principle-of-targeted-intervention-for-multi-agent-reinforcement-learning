"""Gym-owned forward pass for submitted policies (numpy only, no method code).

A submission is the *parameters* of one network from a fixed family; the
evaluator computes the actions itself.  This bounds what a method can compute
per decision (no simulator, planner or hand-written controller runs at test
time) while leaving the training procedure entirely free.

Family "psi-iql-policy-v1" (per-agent recurrent Q-networks, no parameter
sharing; every array has a leading axis of size 3 = agents).  Keys are the
flattened flax parameter paths joined by "," in ``params.safetensors``:

  params,agent_rnn,Dense_0,{kernel,bias}                 obs -> H (ReLU)
  params,agent_rnn,ScannedRNN_0,GRUCell_0,{ir,iz,in}     GRU input gates (kernel, bias)
  params,agent_rnn,ScannedRNN_0,GRUCell_0,{hr,hz}        GRU recurrent gates (kernel)
  params,agent_rnn,ScannedRNN_0,GRUCell_0,hn             GRU recurrent candidate (kernel, bias)
  [optional graph module]
  params,mlp_gnn,{kernel,bias}                           H -> 14 (7 nodes x 2 features)
  params,gnn,GCNLayer_0,Dense_0,{kernel,bias}            2 -> G, one mean-normalised message
                                                         passing step on a fixed 7-node graph,
                                                         then mean pooling
  [optional pre-policy (guidance pathway), used for the targeted agent 0 only]
  params,pre_policy_network,Dense_0,{kernel,bias}        obs -> P (ReLU)
  params,pre_policy_network,ScannedRNN_0,GRUCell_0,...   GRU (P)
  params,pre_policy_network,Dense_1,{kernel,bias}        [P (+ guidance feature)] -> O
  params,q_value_mlp,{kernel,bias}                       [H, G?, O?] -> 5 Q-values

The agent RNN reads the first 18 observation features (or all 19).  The
pre-policy reads all 19 (then its last layer may also take the guidance
feature directly) or the first 18.  Actions are the argmax of the Q-values.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

FAMILY = "psi-iql-policy-v1"
N_AGENTS = 3
N_ACTIONS = 5
OBS_DIM = 19
MAX_HIDDEN = 256
MAX_GRAPH = 64
GNN_ADJ = np.array(
    [
        [1, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1],
        [0, 1, 1, 0, 0, 0, 0],
        [0, 1, 0, 1, 0, 0, 0],
        [0, 1, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 0, 1, 0],
        [0, 1, 0, 0, 0, 0, 1],
    ],
    dtype=np.float32,
)
_DTYPES = {"F32": np.float32, "F64": np.float64, "F16": np.float16}
_MAX_FILE = 64 << 20


class PolicyFormatError(ValueError):
    pass


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = Path(path).read_bytes()
    if len(raw) > _MAX_FILE or len(raw) < 8:
        raise PolicyFormatError("params.safetensors has an implausible size")
    (n,) = struct.unpack("<Q", raw[:8])
    if n <= 0 or 8 + n > len(raw):
        raise PolicyFormatError("corrupt safetensors header")
    try:
        header = json.loads(raw[8 : 8 + n].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PolicyFormatError("corrupt safetensors header") from exc
    data = memoryview(raw)[8 + n :]
    out: dict[str, np.ndarray] = {}
    for key, spec in header.items():
        if key == "__metadata__":
            continue
        dtype = _DTYPES.get(spec.get("dtype"))
        if dtype is None:
            raise PolicyFormatError(f"{key}: unsupported dtype {spec.get('dtype')}")
        shape = tuple(int(s) for s in spec["shape"])
        start, end = (int(o) for o in spec["data_offsets"])
        if not (0 <= start <= end <= len(data)) or end - start != int(np.prod(shape)) * np.dtype(dtype).itemsize:
            raise PolicyFormatError(f"{key}: bad data offsets")
        arr = np.frombuffer(data[start:end], dtype=dtype).reshape(shape).astype(np.float32)
        if not np.all(np.isfinite(arr)):
            raise PolicyFormatError(f"{key}: non-finite parameters")
        out[key] = arr
    return out


def _take(params: dict, key: str, shape: tuple) -> np.ndarray:
    if key not in params:
        raise PolicyFormatError(f"missing parameter {key}")
    arr = params.pop(key)
    if arr.shape != shape:
        raise PolicyFormatError(f"{key} has shape {arr.shape}, expected {shape}")
    return arr


def _dense(x: np.ndarray, w: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """Per-agent dense layer: x (agents, ..., in) @ w (agents, in, out) [+ b (agents, out)]."""
    y = np.matmul(x, w.reshape((w.shape[0],) + (1,) * (x.ndim - 3) + w.shape[1:]))
    if b is not None:
        y = y + b.reshape((b.shape[0],) + (1,) * (y.ndim - 2) + (b.shape[1],))
    return y


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (np.tanh(0.5 * x) + 1.0)


class _GRU:
    def __init__(self, params: dict, prefix: str, d_in: int, d_h: int):
        p = prefix + ",ScannedRNN_0,GRUCell_0,"
        self.d_h = d_h
        self.w = {g: _take(params, p + g + ",kernel", (N_AGENTS, d_in, d_h)) for g in ("ir", "iz", "in")}
        self.b = {g: _take(params, p + g + ",bias", (N_AGENTS, d_h)) for g in ("ir", "iz", "in")}
        self.u = {g: _take(params, p + g + ",kernel", (N_AGENTS, d_h, d_h)) for g in ("hr", "hz", "hn")}
        self.bhn = _take(params, p + "hn,bias", (N_AGENTS, d_h))

    def __call__(self, h: np.ndarray, x: np.ndarray) -> np.ndarray:
        r = _sigmoid(_dense(x, self.w["ir"], self.b["ir"]) + _dense(h, self.u["hr"]))
        z = _sigmoid(_dense(x, self.w["iz"], self.b["iz"]) + _dense(h, self.u["hz"]))
        n = np.tanh(_dense(x, self.w["in"], self.b["in"]) + r * _dense(h, self.u["hn"], self.bhn))
        return (1.0 - z) * n + z * h


class FamilyPolicy:
    """Greedy policy of one training seed, computed by the evaluator."""

    def __init__(self, seed_dir: Path):
        seed_dir = Path(seed_dir)
        cfg_path = seed_dir / "policy_config.json"
        if not cfg_path.is_file():
            raise PolicyFormatError("missing policy_config.json")
        cfg = json.loads(cfg_path.read_text())
        if not isinstance(cfg, dict) or cfg.get("format") != FAMILY:
            raise PolicyFormatError(f"policy_config.json must declare format {FAMILY!r}")
        if not (seed_dir / "params.safetensors").is_file():
            raise PolicyFormatError("missing params.safetensors")
        params = read_safetensors(seed_dir / "params.safetensors")

        a = "params,agent_rnn,"
        if a + "Dense_0,kernel" not in params:
            raise PolicyFormatError("missing agent_rnn parameters")
        k = params[a + "Dense_0,kernel"]
        if k.ndim != 3 or k.shape[0] != N_AGENTS or k.shape[1] not in (OBS_DIM - 1, OBS_DIM):
            raise PolicyFormatError("agent_rnn Dense_0 kernel must be (3, 18|19, H)")
        self.obs_in, self.h = int(k.shape[1]), int(k.shape[2])
        if not 1 <= self.h <= MAX_HIDDEN:
            raise PolicyFormatError(f"hidden size must be in 1..{MAX_HIDDEN}")
        self.w_in = _take(params, a + "Dense_0,kernel", (N_AGENTS, self.obs_in, self.h))
        self.b_in = _take(params, a + "Dense_0,bias", (N_AGENTS, self.h))
        self.gru = _GRU(params, "params,agent_rnn", self.h, self.h)
        q_in = self.h

        self.use_gnn = "params,mlp_gnn,kernel" in params
        if self.use_gnn:
            g = params.get("params,gnn,GCNLayer_0,Dense_0,kernel")
            if g is None or g.ndim != 3:
                raise PolicyFormatError("graph module needs gnn,GCNLayer_0,Dense_0")
            self.g = int(g.shape[2])
            if not 1 <= self.g <= MAX_GRAPH:
                raise PolicyFormatError(f"graph feature size must be in 1..{MAX_GRAPH}")
            self.w_mg = _take(params, "params,mlp_gnn,kernel", (N_AGENTS, self.h, 14))
            self.b_mg = _take(params, "params,mlp_gnn,bias", (N_AGENTS, 14))
            self.w_g = _take(params, "params,gnn,GCNLayer_0,Dense_0,kernel", (N_AGENTS, 2, self.g))
            self.b_g = _take(params, "params,gnn,GCNLayer_0,Dense_0,bias", (N_AGENTS, self.g))
            self.adj = GNN_ADJ / GNN_ADJ.sum(axis=-1, keepdims=True)
            q_in += self.g

        pp = "params,pre_policy_network,"
        self.use_pp = pp + "Dense_0,kernel" in params
        if self.use_pp:
            k0 = params[pp + "Dense_0,kernel"]
            if k0.ndim != 3 or k0.shape[1] not in (OBS_DIM - 1, OBS_DIM):
                raise PolicyFormatError("pre-policy Dense_0 kernel must be (3, 18|19, P)")
            self.pp_in, self.ph = int(k0.shape[1]), int(k0.shape[2])
            if not 1 <= self.ph <= MAX_HIDDEN:
                raise PolicyFormatError(f"pre-policy hidden size must be in 1..{MAX_HIDDEN}")
            k1 = params.get(pp + "Dense_1,kernel")
            if k1 is None or k1.ndim != 3:
                raise PolicyFormatError("missing pre-policy Dense_1")
            self.skip = self.pp_in == OBS_DIM and int(k1.shape[1]) == self.ph + 1
            self.po = int(k1.shape[2])
            if not 1 <= self.po <= MAX_HIDDEN:
                raise PolicyFormatError(f"pre-policy output size must be in 1..{MAX_HIDDEN}")
            self.w_p0 = _take(params, pp + "Dense_0,kernel", (N_AGENTS, self.pp_in, self.ph))
            self.b_p0 = _take(params, pp + "Dense_0,bias", (N_AGENTS, self.ph))
            self.pgru = _GRU(params, "params,pre_policy_network", self.ph, self.ph)
            self.w_p1 = _take(params, pp + "Dense_1,kernel", (N_AGENTS, self.ph + int(self.skip), self.po))
            self.b_p1 = _take(params, pp + "Dense_1,bias", (N_AGENTS, self.po))
            self.mask = (np.arange(N_AGENTS) < 1).astype(np.float32).reshape(N_AGENTS, 1, 1)
            q_in += self.po

        self.w_q = _take(params, "params,q_value_mlp,kernel", (N_AGENTS, q_in, N_ACTIONS))
        self.b_q = _take(params, "params,q_value_mlp,bias", (N_AGENTS, N_ACTIONS))
        if params:
            raise PolicyFormatError(f"unexpected parameters: {sorted(params)[:5]}")

    def reset(self, num_envs: int) -> None:
        self.hs = np.zeros((N_AGENTS, num_envs, self.h), dtype=np.float32)
        if self.use_pp:
            self.phs = np.zeros((N_AGENTS, num_envs, self.ph), dtype=np.float32)

    def act(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32)
        x = np.maximum(_dense(obs[..., : self.obs_in], self.w_in, self.b_in), 0.0)
        self.hs = self.gru(self.hs, x)
        feats = [self.hs]
        if self.use_gnn:
            nodes = _dense(self.hs, self.w_mg, self.b_mg).reshape(N_AGENTS, -1, 7, 2)
            node = _dense(nodes, self.w_g, self.b_g)  # (agents, envs, 7, G)
            node = np.einsum("uv,anvg->anug", self.adj, node)
            feats.append(node.mean(axis=2))
        if self.use_pp:
            p_obs = obs[..., : self.pp_in]
            y = np.maximum(_dense(p_obs, self.w_p0, self.b_p0), 0.0)
            self.phs = self.pgru(self.phs, y)
            e = self.phs
            if self.skip:
                e = np.concatenate([e, p_obs[..., -1:]], axis=-1)
            feats.append(_dense(e, self.w_p1, self.b_p1) * self.mask)
        q = _dense(np.concatenate(feats, axis=-1), self.w_q, self.b_q)
        return np.argmax(q, axis=-1).astype(np.int64)
