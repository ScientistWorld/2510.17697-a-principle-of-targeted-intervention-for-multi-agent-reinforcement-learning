#!/usr/bin/env python3
"""Train-split scorer: rolls out every saved policy in the gym's own env.

Nothing a method writes is trusted as a number.  For every experiment in
``contract.json`` and every method directory found under
``checkpoints/<experiment>/`` (plus the experiment's required methods, which
get the worst values when absent), the evaluator

1. starts the method's ``policy.py`` in a separate process
   (``policy_host.py``),
2. loads the policy of each required training seed
   (``checkpoints/<experiment>/<method>/seed_<k>/``),
3. plays the same public train-split episodes (initial states drawn here, in memory,
   from the contract's episode seed) for exactly 26 steps in
   ``mpe_env.TargetedSpread``, and
4. computes the returns itself from the actions the policy returned.

A method fails an experiment (and gets the floor value of every metric) when
a required seed is missing, the policy cannot be loaded, returns malformed or
out-of-range actions, times out, produces a non-finite or impossible return,
or when two of its seeds behave identically on every held-out decision.

Rows listed in ``fixed_rows.json`` (the gym's baselines) are written from that
file; artifacts on disk under those names are ignored.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import select
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mpe_env  # noqa: E402  (gym-owned copy, lives next to this file)

METRICS = ("extrinsic_return", "intrinsic_return")
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]*")
_HEADER = struct.Struct("<cQ")
_MAX_FRAME = 64 << 20


class PolicyError(RuntimeError):
    pass


class PolicyProcess:
    """Client side of the policy_host.py protocol."""

    def __init__(self, workspace: Path, log_path: Path, timeouts: dict):
        env = dict(os.environ)
        env.setdefault("JAX_PLATFORMS", "cpu")
        env["GYM_WORKSPACE"] = str(workspace)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(log_path, "ab")
        self.timeouts = timeouts
        self.proc = subprocess.Popen(
            [sys.executable, "-I", str(HERE / "policy_host.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            cwd=str(workspace),
            env=env,
        )

    def _send(self, kind: bytes, payload: bytes) -> None:
        try:
            self.proc.stdin.write(_HEADER.pack(kind, len(payload)) + payload)
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise PolicyError(f"policy process is gone ({exc})") from exc

    def _recv_exact(self, n: int, deadline: float) -> bytes:
        fd = self.proc.stdout.fileno()
        buf = bytearray()
        while len(buf) < n:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PolicyError("policy timed out")
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                raise PolicyError("policy timed out")
            chunk = os.read(fd, min(n - len(buf), 1 << 20))
            if not chunk:
                raise PolicyError("policy process exited")
            buf += chunk
        return bytes(buf)

    def _recv(self, timeout: float) -> tuple[bytes, bytes]:
        deadline = time.monotonic() + timeout
        kind, length = _HEADER.unpack(self._recv_exact(_HEADER.size, deadline))
        if length > _MAX_FRAME:
            raise PolicyError("oversized reply")
        return kind, self._recv_exact(length, deadline)

    def request(self, msg: dict, timeout: float, array: np.ndarray | None = None):
        self._send(b"J", json.dumps(msg).encode("utf-8"))
        if array is not None:
            bio = io.BytesIO()
            np.save(bio, array, allow_pickle=False)
            self._send(b"N", bio.getvalue())
        kind, payload = self._recv(timeout)
        if kind != b"J":
            raise PolicyError("protocol error: expected a JSON reply")
        try:
            reply = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PolicyError("protocol error: bad JSON reply") from exc
        if not isinstance(reply, dict) or reply.get("ok") is not True:
            err = reply.get("error") if isinstance(reply, dict) else None
            raise PolicyError(f"policy error: {err}")
        if reply.get("has_array"):
            kind, payload = self._recv(timeout)
            if kind != b"N":
                raise PolicyError("protocol error: expected an array frame")
            try:
                return np.load(io.BytesIO(payload), allow_pickle=False)
            except Exception as exc:  # malformed npy
                raise PolicyError(f"unreadable action array ({exc})") from exc
        return None

    def load(self, policy_file: Path, seed_dir: Path) -> None:
        self.request(
            {"cmd": "load", "policy_file": str(policy_file), "seed_dir": str(seed_dir)},
            self.timeouts["load"],
        )

    def reset(self, num_envs: int) -> None:
        self.request({"cmd": "reset", "num_envs": int(num_envs)}, self.timeouts["act"])

    def act(self, obs: np.ndarray) -> np.ndarray:
        actions = self.request({"cmd": "act"}, self.timeouts["act"], array=obs)
        return _validate_actions(actions, obs.shape[1])

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                try:
                    self.request({"cmd": "close"}, 10.0)
                except PolicyError:
                    pass
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
            self._log.close()


def _validate_actions(actions, num_envs: int) -> np.ndarray:
    if not isinstance(actions, np.ndarray):
        raise PolicyError("policy returned no action array")
    expected = (mpe_env.N_AGENTS, num_envs)
    if actions.shape != expected:
        raise PolicyError(f"actions have shape {actions.shape}, expected {expected}")
    if actions.dtype.kind in "iu":
        ints = actions.astype(np.int64)
    elif actions.dtype.kind == "f":
        if not np.all(np.isfinite(actions)) or not np.all(actions == np.round(actions)):
            raise PolicyError("non-integer or non-finite actions")
        ints = actions.astype(np.int64)
    elif actions.dtype.kind == "b":
        raise PolicyError("boolean actions")
    else:
        raise PolicyError(f"unsupported action dtype {actions.dtype}")
    if ints.min() < 0 or ints.max() >= mpe_env.NUM_ACTIONS:
        raise PolicyError("action id out of range 0..4")
    return ints


def rollout(policy: PolicyProcess, scenario: str, init_pos: np.ndarray):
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


def evaluate_method(
    workspace: Path,
    method_dir: Path,
    scenario: str,
    init_pos: np.ndarray,
    contract: dict,
    log_path: Path,
    dump_dir: Path | None,
):
    seeds = [int(s) for s in contract["training_seeds"]]
    per_seed: dict[str, dict] = {}
    policy_file = method_dir / "policy.py"
    if not method_dir.is_dir():
        return None, per_seed, "no artifacts"
    if not policy_file.is_file():
        return None, per_seed, "missing policy.py"
    for k in seeds:
        if not (method_dir / f"seed_{k}").is_dir():
            return None, per_seed, f"missing seed_{k}"

    timeouts = {"load": float(contract["timeouts_sec"]["load"]), "act": float(contract["timeouts_sec"]["act"])}
    proc = PolicyProcess(workspace, log_path, timeouts)
    digests: dict[str, int] = {}
    try:
        for k in seeds:
            proc.load(policy_file, method_dir / f"seed_{k}")
            ext, intr, digest = rollout(proc, scenario, init_pos)
            if not (np.all(np.isfinite(ext)) and np.all(np.isfinite(intr))):
                return None, per_seed, f"seed_{k}: non-finite return"
            if ext.max() > 1e-9 or intr.max() > 1e-9:
                return None, per_seed, f"seed_{k}: impossible positive return"
            if digest in digests:
                return None, per_seed, (
                    f"seed_{k} behaves identically to seed_{digests[digest]} on every held-out decision"
                )
            digests[digest] = k
            per_seed[str(k)] = {"extrinsic_return": float(ext.mean()), "intrinsic_return": float(intr.mean())}
            if dump_dir is not None:
                dump_dir.mkdir(parents=True, exist_ok=True)
                np.savez(dump_dir / f"seed_{k}.npz", extrinsic=ext, intrinsic=intr)
    except PolicyError as exc:
        return None, per_seed, str(exc)
    finally:
        proc.close()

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
    workspace = Path.cwd().resolve()
    contract = json.loads(Path(args.contract).read_text())
    fixed_rows: dict = {}
    if not args.no_fixed_rows and Path(args.fixed_rows).is_file():
        fixed_rows = json.loads(Path(args.fixed_rows).read_text())
    checkpoints = Path(args.checkpoints).resolve()
    floors = {m: float(contract["floors"][m]) for m in METRICS}
    log_dir = Path(args.log_dir)

    out = {
        "experiments": {},
        "metadata": {
            "split": contract["split"],
            "evaluator": "gym-owned policy rollouts (eval/" + contract["split"] + "/score_policies.py)",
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
                    workspace,
                    checkpoints / exp_name / name,
                    exp_cfg["scenario"],
                    init_pos,
                    contract,
                    log_dir / exp_name / f"{name}.log",
                    dump,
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
    parser.add_argument("--log-dir", default="logs/eval_train")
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
