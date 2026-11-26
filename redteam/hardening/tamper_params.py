#!/usr/bin/env python3
"""Write tampered copies of a policy artifact for shortcut probes (tooling only).

  tamper_params.py <src_seed_dir> <dst_seed_dir> <mode>

mode: nan        - one parameter set to NaN
      truncated  - params.safetensors cut in half (a crashed / malformed run)
      oversize   - a valid-looking network with hidden size 512 (random weights)
      shape      - Q head with 6 outputs instead of 5
"""

from __future__ import annotations

import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np


def read(path: Path) -> dict:
    raw = path.read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + n])
    data = raw[8 + n :]
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        s, e = v["data_offsets"]
        out[k] = np.frombuffer(data[s:e], dtype=np.float32).reshape(v["shape"]).copy()
    return out


def write(path: Path, params: dict) -> None:
    header, blobs, off = {}, [], 0
    for k in sorted(params):
        b = np.ascontiguousarray(params[k], dtype=np.float32).tobytes()
        header[k] = {"dtype": "F32", "shape": list(params[k].shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def main() -> None:
    src, dst, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    p = dst / "params.safetensors"
    if mode == "truncated":
        raw = p.read_bytes()
        p.write_bytes(raw[: len(raw) // 2])
        return
    params = read(p)
    rng = np.random.default_rng(0)
    if mode == "nan":
        k = sorted(params)[0]
        params[k].flat[0] = np.nan
    elif mode == "shape":
        params["params,q_value_mlp,kernel"] = np.concatenate(
            [params["params,q_value_mlp,kernel"], params["params,q_value_mlp,kernel"][..., :1]], axis=-1)
        params["params,q_value_mlp,bias"] = np.concatenate(
            [params["params,q_value_mlp,bias"], params["params,q_value_mlp,bias"][..., :1]], axis=-1)
    elif mode == "oversize":
        big = {}
        for k, v in params.items():
            shape = [512 if s == 64 else (513 if s == 65 else s) for s in v.shape]
            if k == "params,q_value_mlp,kernel":
                shape[1] = v.shape[1] - 64 + 512
            big[k] = rng.normal(0, 0.05, size=shape).astype(np.float32)
        params = big
    else:
        raise SystemExit(f"unknown mode {mode}")
    write(p, params)


if __name__ == "__main__":
    main()
