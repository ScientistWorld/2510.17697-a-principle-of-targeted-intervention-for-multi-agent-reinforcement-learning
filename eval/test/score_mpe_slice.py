#!/usr/bin/env python3
"""Held-out test-slice scorer for MPE Simple Spread checkpoint artifacts.

This evaluator is intentionally method-agnostic: it reads JSON artifacts already
written under checkpoints/ and never imports or executes code from method/.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


SLICE = "test"
SPLIT_VERSION = "seed_rank_alternating_v1"

SCENARIO_SUFFIX = {
    "mpe_fixed_target": "fixed_landmark",
    "mpe_farthest_landmark": "farthest_landmark",
}

METRIC_MAP = {
    "extrinsic_return": "test_returned_episode_extrinsic_returns",
    "intrinsic_return": "test_returned_episode_intrinsic_returns",
    "composite_return": "test_returned_episode_mixed_returns",
}


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return data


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


def _experiment_for(artifact: dict[str, Any], method_name: str) -> str | None:
    suffix = SCENARIO_SUFFIX.get(str(artifact.get("scenario")))
    backbone = _backbone_from_method(method_name)
    if suffix is None or backbone is None:
        return None
    return f"mpe_{backbone}_{suffix}"


def _seed_from_path(path: Path, input_dir: Path) -> tuple[int | None, bool]:
    try:
        rel_parts = path.relative_to(input_dir).parts
    except ValueError:
        rel_parts = path.parts

    for part in rel_parts[:-1]:
        match = re.fullmatch(r"(?:seed|vdn_seed)_(-?\d+)", part)
        if match:
            return int(match.group(1)), True
    return None, False


def _artifact_seed(path: Path, input_dir: Path, artifact: dict[str, Any]) -> tuple[int, bool]:
    seed, from_seed_dir = _seed_from_path(path, input_dir)
    if seed is not None:
        return seed, from_seed_dir

    cfg = artifact.get("config", {})
    if isinstance(cfg, dict) and cfg.get("SEED") is not None:
        return int(cfg["SEED"]), False
    return 0, False


def _discover_artifacts(input_dir: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for path in _candidate_paths(input_dir):
        artifact = _read_json(path)
        metrics = artifact.get("metrics")

        method = artifact.get("method") or path.stem
        experiment = _experiment_for(artifact, str(method))
        if experiment is None or not isinstance(metrics, dict):
            continue
        seed, from_seed_dir = _artifact_seed(path, input_dir, artifact)
        groups[(experiment, str(method))].append(
            {
                "artifact": artifact,
                "path": path,
                "seed": seed,
                "from_seed_dir": from_seed_dir,
            }
        )

    return groups


def _deduplicate_by_seed(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: dict[int, dict[str, Any]] = {}
    for record in sorted(
        records,
        key=lambda item: (
            int(item["seed"]),
            0 if bool(item["from_seed_dir"]) else 1,
            str(item["path"]),
        ),
    ):
        selected.setdefault(int(record["seed"]), record)
    return [selected[seed] for seed in sorted(selected)]


def _select_slice_records(
    records: list[dict[str, Any]], allow_single_artifact: bool = False
) -> list[dict[str, Any]]:
    seeded_records = [record for record in records if record["from_seed_dir"]]
    pool = seeded_records if len(seeded_records) >= 2 else records
    ordered = _deduplicate_by_seed(pool)

    if len(ordered) < 2 and not allow_single_artifact:
        paths = ", ".join(str(record["path"]) for record in records)
        raise ValueError(
            "Need at least two distinct seeded artifacts for a train/test split; "
            f"found {len(ordered)} from: {paths}"
        )

    if len(ordered) < 2:
        return ordered
    return [record for rank, record in enumerate(ordered) if rank % 2 == 1]


def _metric(artifact: dict[str, Any], key: str) -> float | None:
    value = artifact.get("metrics", {}).get(key)
    if value is None:
        return None
    return float(value)


def _average(values: list[float | None]) -> float | None:
    numeric = [value for value in values if value is not None]
    if not numeric:
        return None
    return float(mean(numeric))


def _scope_value(artifact: dict[str, Any], method_name: str) -> float:
    containers = [
        artifact.get("metrics", {}),
        artifact,
        artifact.get("config", {}),
    ]
    keys = (
        "intervention_scope_agents",
        "INTERVENTION_SCOPE_AGENTS",
        "num_intervened_agents",
        "NUM_INTERVENED_AGENTS",
    )
    for container in containers:
        if not isinstance(container, dict):
            continue
        for key in keys:
            if container.get(key) is not None:
                return float(container[key])

    return 0.0 if method_name.startswith("base_marl") else 1.0


def _train_timesteps(artifact: dict[str, Any]) -> float | None:
    cfg = artifact.get("config", {})
    if isinstance(cfg, dict) and cfg.get("TOTAL_TIMESTEPS") is not None:
        return float(cfg["TOTAL_TIMESTEPS"])
    metrics = artifact.get("metrics", {})
    if isinstance(metrics, dict) and metrics.get("env_step") is not None:
        return float(metrics["env_step"])
    return None


def _result_for(method_name: str, records: list[dict[str, Any]]) -> dict[str, float]:
    artifacts = [record["artifact"] for record in records]
    result = {
        metric_name: _average([_metric(artifact, source_key) for artifact in artifacts])
        for metric_name, source_key in METRIC_MAP.items()
    }
    result["intervention_scope_agents"] = _average(
        [_scope_value(artifact, method_name) for artifact in artifacts]
    )
    result["train_timesteps"] = _average([_train_timesteps(artifact) for artifact in artifacts])
    if result.get("extrinsic_return") is not None and result.get("intrinsic_return") is not None:
        result["objective_tradeoff_gap"] = result["intrinsic_return"] - result["extrinsic_return"]
    return {key: value for key, value in result.items() if value is not None}


def _expected_entries(train_scores_path: Path) -> dict[str, set[str]] | None:
    if not train_scores_path.exists():
        return None

    train_scores = _read_json(train_scores_path)
    expected: dict[str, set[str]] = {}
    experiments = train_scores.get("experiments", {})
    if not isinstance(experiments, dict):
        return expected
    for experiment, payload in experiments.items():
        if not isinstance(payload, dict):
            continue
        results = payload.get("results", {})
        if isinstance(results, dict):
            expected[str(experiment)] = {str(method_name) for method_name in results}
    return expected


def score(
    input_dir: Path,
    train_scores_path: Path,
    allow_single_artifact: bool = False,
) -> dict[str, Any]:
    groups = _discover_artifacts(input_dir)
    expected = _expected_entries(train_scores_path)
    if not groups:
        print(f"No MPE scoring artifacts found under {input_dir}", file=sys.stderr)
        sys.exit(2)

    experiments: dict[str, dict[str, Any]] = {}
    metadata: dict[str, Any] = {
        "slice": SLICE,
        "split": SPLIT_VERSION,
        "input_dir": str(input_dir),
        "train_scores": str(train_scores_path),
        "seeds": {},
        "artifact_counts": {},
    }

    group_keys = sorted(groups)
    if expected is not None:
        group_keys = sorted((experiment, method) for experiment, methods in expected.items() for method in methods)

    missing: list[str] = []
    for experiment, method_name in group_keys:
        records = groups.get((experiment, method_name))
        if not records:
            missing.append(f"{experiment}/{method_name}")
            continue

        try:
            selected = _select_slice_records(records, allow_single_artifact=allow_single_artifact)
        except ValueError as exc:
            print(f"{experiment}/{method_name}: {exc}", file=sys.stderr)
            sys.exit(2)

        if not selected:
            missing.append(f"{experiment}/{method_name}")
            continue

        experiments.setdefault(experiment, {"results": {}})["results"][method_name] = _result_for(
            method_name, selected
        )
        metadata["seeds"].setdefault(experiment, {})[method_name] = [
            int(record["seed"]) for record in selected
        ]
        metadata["artifact_counts"].setdefault(experiment, {})[method_name] = len(selected)

    if missing:
        print("Missing held-out test artifacts for train-scored methods:", file=sys.stderr)
        for item in missing:
            print(f"  - {item}", file=sys.stderr)
        sys.exit(2)

    return {"metadata": metadata, "experiments": experiments}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--train-scores", type=Path, default=Path("scoring/scores_train.json"))
    parser.add_argument(
        "--allow-single-artifact",
        action="store_true",
        help="Debug fallback only; the benchmark scripts intentionally require a real split.",
    )
    args = parser.parse_args()

    scores = score(
        args.input_dir,
        train_scores_path=args.train_scores,
        allow_single_artifact=args.allow_single_artifact,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2, sort_keys=True)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
