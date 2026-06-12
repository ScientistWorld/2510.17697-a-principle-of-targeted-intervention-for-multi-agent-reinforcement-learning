#!/usr/bin/env python3
"""Score MPE Simple Spread artifacts produced by method/baseline scripts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean


EXPERIMENT_FILES = {
    "mpe_iql_fixed_landmark": {
        "base_marl_iql": "mpe_iql_base.json",
        "intrinsic_reward_iql": "mpe_iql_intrinsic.json",
        "psi_iql": "mpe_iql_psi.json",
    },
    "mpe_iql_farthest_landmark": {
        "base_marl_iql_scenario2": "mpe_iql_scenario2_base.json",
        "intrinsic_reward_iql_scenario2": "mpe_iql_scenario2_intrinsic.json",
        "psi_iql_scenario2": "mpe_iql_scenario2_psi.json",
    },
}

SCENARIO_SUFFIX = {
    "mpe_fixed_target": "fixed_landmark",
    "mpe_farthest_landmark": "farthest_landmark",
}

METRIC_MAP = {
    "extrinsic_return": "test_returned_episode_extrinsic_returns",
    "intrinsic_return": "test_returned_episode_intrinsic_returns",
    "composite_return": "test_returned_episode_mixed_returns",
}


def _read_artifact(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _metric(artifact: dict, key: str) -> float | None:
    value = artifact.get("metrics", {}).get(key)
    if value is None:
        return None
    return float(value)


def _artifact_paths(input_dir: Path, filename: str) -> list[Path]:
    paths = []
    canonical = input_dir / filename
    if canonical.exists():
        paths.append(canonical)
    paths.extend(sorted(input_dir.glob(f"seed_*/{filename}")))
    paths.extend(sorted(input_dir.glob(f"seeds/seed_*/{filename}")))
    return paths


def _candidate_paths(input_dir: Path) -> list[Path]:
    paths: set[Path] = set()
    for pattern in ("*.json", "seed_*/*.json", "seeds/seed_*/*.json", "vdn_seed_*/*.json"):
        paths.update(input_dir.glob(pattern))
    return sorted(paths)


def _backbone_from_method(method_name: str) -> str | None:
    for backbone in ("iql", "vdn", "qmix"):
        if f"_{backbone}" in method_name or method_name.endswith(backbone):
            return backbone
    return None


def _experiment_for(artifact: dict, method_name: str) -> str | None:
    scenario = str(artifact.get("scenario"))
    suffix = SCENARIO_SUFFIX.get(scenario)
    backbone = _backbone_from_method(method_name)
    if suffix is None or backbone is None:
        return None
    return f"mpe_{backbone}_{suffix}"


def _average(values: list[float | None]) -> float | None:
    numeric = [v for v in values if v is not None]
    if not numeric:
        return None
    return float(mean(numeric))


def _result_for(method_name: str, artifacts: list[dict]) -> dict:
    configs = [artifact.get("config", {}) for artifact in artifacts]
    result = {
        metric_name: _average([_metric(artifact, source_key) for artifact in artifacts])
        for metric_name, source_key in METRIC_MAP.items()
    }
    result.update({
        "train_timesteps": _average([float(cfg.get("TOTAL_TIMESTEPS", 0)) for cfg in configs]),
        "intervention_scope_agents": 0.0 if method_name.startswith("base_marl") else 1.0,
    })
    if result.get("extrinsic_return") is not None and result.get("intrinsic_return") is not None:
        result["objective_tradeoff_gap"] = result["intrinsic_return"] - result["extrinsic_return"]
    return {k: v for k, v in result.items() if v is not None}


def _missing_artifacts(input_dir: Path) -> list[str]:
    missing = []
    for experiment_name, method_files in EXPERIMENT_FILES.items():
        for method_name, filename in method_files.items():
            if not _artifact_paths(input_dir, filename):
                missing.append(f"{experiment_name}/{method_name}: {input_dir / filename}")
    return missing


def score(input_dir: Path, allow_partial: bool = False) -> dict:
    if not allow_partial:
        missing = _missing_artifacts(input_dir)
        if missing:
            print("Missing required scoring artifacts:", file=sys.stderr)
            for item in missing:
                print(f"  - {item}", file=sys.stderr)
            sys.exit(2)

    experiments = {}
    for experiment_name, method_files in EXPERIMENT_FILES.items():
        results = {}
        for method_name, filename in method_files.items():
            paths = _artifact_paths(input_dir, filename)
            if not paths:
                continue
            artifacts = [_read_artifact(path) for path in paths]
            results[method_name] = _result_for(method_name, artifacts)
        if results:
            experiments[experiment_name] = {"results": results}

    for path in _candidate_paths(input_dir):
        artifact = _read_artifact(path)
        method_name = str(artifact.get("method") or path.stem)
        experiment_name = _experiment_for(artifact, method_name)
        if experiment_name is None:
            continue
        experiments.setdefault(experiment_name, {"results": {}})
        if method_name in experiments[experiment_name]["results"]:
            continue
        paths = [
            candidate
            for candidate in _candidate_paths(input_dir)
            if str(_read_artifact(candidate).get("method") or candidate.stem) == method_name
            and _experiment_for(_read_artifact(candidate), method_name) == experiment_name
        ]
        artifacts = [_read_artifact(candidate) for candidate in paths]
        experiments[experiment_name]["results"][method_name] = _result_for(method_name, artifacts)

    return {"experiments": experiments}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Write scores for available artifacts only. scripts/evaluate.sh intentionally does not use this.",
    )
    args = parser.parse_args()

    scores = score(args.input_dir, allow_partial=args.allow_partial)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2, sort_keys=True)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
