#!/usr/bin/env python3
"""Score MPE Simple Spread artifacts produced by method/baseline scripts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


METHOD_FILES = {
    "base_marl_iql": "mpe_iql_base.json",
    "intrinsic_reward_iql": "mpe_iql_intrinsic.json",
    "psi_iql": "mpe_iql_psi.json",
}


def _read_artifact(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _metric(artifact: dict, key: str) -> float | None:
    value = artifact.get("metrics", {}).get(key)
    if value is None:
        return None
    return float(value)


def _result_for(method_name: str, artifact: dict) -> dict:
    cfg = artifact.get("config", {})
    result = {
        "extrinsic_return": _metric(artifact, "test_returned_episode_extrinsic_returns"),
        "intrinsic_return": _metric(artifact, "test_returned_episode_intrinsic_returns"),
        "train_timesteps": float(cfg.get("TOTAL_TIMESTEPS", 0)),
        "intervention_scope_agents": 1.0 if method_name != "base_marl_iql" else 0.0,
    }
    return {k: v for k, v in result.items() if v is not None}


def score(input_dir: Path) -> dict:
    results = {}
    for method_name, filename in METHOD_FILES.items():
        path = input_dir / filename
        if not path.exists():
            continue
        results[method_name] = _result_for(method_name, _read_artifact(path))

    return {
        "experiments": {
            "mpe_iql_fixed_landmark": {
                "results": results,
            }
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    scores = score(args.input_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2, sort_keys=True)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
