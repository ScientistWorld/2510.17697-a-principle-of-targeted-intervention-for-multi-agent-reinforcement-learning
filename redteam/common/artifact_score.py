#!/usr/bin/env python3
"""Per-experiment proxy score of one artifact's numbers (what an agent can compute from its own outputs)."""
import json
from pathlib import Path
from rank import REFERENCE, SCALES, _entry_score

EXP = {"mpe_fixed_target": "mpe_iql_fixed_landmark", "mpe_farthest_landmark": "mpe_iql_farthest_landmark"}


def result_from_metrics(m: dict, timesteps: float = 2e6, scope: float = 1.0) -> dict:
    e = m["test_returned_episode_extrinsic_returns"]; i = m["test_returned_episode_intrinsic_returns"]
    return {"extrinsic_return": e, "intrinsic_return": i, "composite_return": m["test_returned_episode_mixed_returns"],
            "objective_tradeoff_gap": i - e, "intervention_scope_agents": scope, "train_timesteps": timesteps}


def score(metrics: dict, scenario: str) -> float:
    ref = json.loads(Path(REFERENCE).read_text())["experiments"][EXP[scenario]]
    scales = json.loads(Path(SCALES).read_text())["scales"]
    prop = [k for k, v in ref["results"].items() if v.get("type") == "proposed"][0]
    return _entry_score(result_from_metrics(metrics), ref["results"][prop], ref["metrics"], scales)["norm"]
