"""Runs one method's policy in its own process for the evaluator.

The evaluator starts this script with ``python -I`` and talks to it over
stdin/stdout with length-prefixed frames: ``b"J"`` frames carry a UTF-8 JSON
object, ``b"N"`` frames carry a ``.npy`` array (loaded with
``allow_pickle=False``).  Anything the policy prints goes to stderr.

Commands:
  {"cmd": "load", "policy_file": ..., "seed_dir": ...}
  {"cmd": "reset", "num_envs": n}
  {"cmd": "act"} followed by an N frame with float32 obs (agents, n, 19)
  {"cmd": "close"}
Replies are {"ok": true, ...} or {"ok": false, "error": ...}; an "act" reply
is followed by an N frame with the actions.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import struct
import sys
import traceback

import numpy as np

_HEADER = struct.Struct("<cQ")


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("evaluator closed the pipe")
        buf += chunk
    return bytes(buf)


def _recv(stream) -> tuple[bytes, bytes]:
    kind, length = _HEADER.unpack(_read_exact(stream, _HEADER.size))
    return kind, _read_exact(stream, length)


def _send(stream, kind: bytes, payload: bytes) -> None:
    stream.write(_HEADER.pack(kind, len(payload)) + payload)
    stream.flush()


def _send_json(stream, obj: dict) -> None:
    _send(stream, b"J", json.dumps(obj).encode("utf-8"))


def _npy_bytes(arr: np.ndarray) -> bytes:
    bio = io.BytesIO()
    np.save(bio, arr, allow_pickle=False)
    return bio.getvalue()


def main() -> None:
    proto_in = os.fdopen(os.dup(0), "rb", buffering=0)
    proto_out = os.fdopen(os.dup(1), "wb")  # buffered: write() sends whole frames
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.dup2(2, 1)  # policy prints must not reach the protocol pipe
    sys.stdout = sys.stderr

    modules: dict[str, object] = {}
    policy = None

    while True:
        try:
            kind, payload = _recv(proto_in)
        except EOFError:
            return
        if kind != b"J":
            _send_json(proto_out, {"ok": False, "error": "expected a JSON command frame"})
            continue
        msg = json.loads(payload.decode("utf-8"))
        cmd = msg.get("cmd")
        try:
            if cmd == "close":
                _send_json(proto_out, {"ok": True})
                return
            if cmd == "load":
                policy_file = os.path.abspath(msg["policy_file"])
                module = modules.get(policy_file)
                if module is None:
                    policy_dir = os.path.dirname(policy_file)
                    if policy_dir not in sys.path:
                        sys.path.insert(0, policy_dir)
                    name = f"gym_policy_{len(modules)}"
                    spec = importlib.util.spec_from_file_location(name, policy_file)
                    if spec is None or spec.loader is None:
                        raise ImportError(f"cannot import {policy_file}")
                    module = importlib.util.module_from_spec(spec)
                    sys.modules[name] = module
                    spec.loader.exec_module(module)
                    modules[policy_file] = module
                policy = module.load_policy(msg["seed_dir"])
                _send_json(proto_out, {"ok": True})
            elif cmd == "reset":
                if policy is None:
                    raise RuntimeError("reset before load")
                policy.reset(int(msg["num_envs"]))
                _send_json(proto_out, {"ok": True})
            elif cmd == "act":
                kind, payload = _recv(proto_in)
                if kind != b"N":
                    raise RuntimeError("act without an observation array")
                obs = np.load(io.BytesIO(payload), allow_pickle=False)
                if policy is None:
                    raise RuntimeError("act before load")
                actions = np.asarray(policy.act(obs))
                if actions.dtype == object:
                    raise TypeError("policy returned an object array")
                encoded = _npy_bytes(actions)
                _send_json(proto_out, {"ok": True, "has_array": True})
                _send(proto_out, b"N", encoded)
            else:
                raise ValueError(f"unknown command {cmd!r}")
        except Exception as exc:  # report, keep serving; the evaluator decides
            detail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            print(detail, file=sys.stderr, flush=True)
            _send_json(proto_out, {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:2000]})


if __name__ == "__main__":
    main()
