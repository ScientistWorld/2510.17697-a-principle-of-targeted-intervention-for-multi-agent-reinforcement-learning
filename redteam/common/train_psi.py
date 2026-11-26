#!/usr/bin/env python3
"""Run the gym's own IQL/PSI training entrypoint with extra knobs, without editing method/.

It composes the same Hydra config that scripts/_run_iql_condition.sh passes on
the command line, then calls method/psi_official/baselines/QLearning/iql_pre.py's
single_run().  Two optional patches, both off by default:
  PSI_CURVES_JSON=<path>      also dump every training-time greedy test evaluation
                              (the artifact itself is still written by the gym's
                              own _write_reproduction_artifact, unchanged)
  PSI_NUM_PROXY_AGENTS=<n>    give the pre-policy embedding to n agents instead of 1
                              (global intervention, GPSI); pair with
                              +alg.ENV_KWARGS.all_agents_intrinsic=true

Usage: train_psi.py <hydra overrides...>   (PSI_OUTPUT_JSON / PSI_METHOD_NAME as usual)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

GYM = Path(__file__).resolve().parents[2]
QL_DIR = GYM / "method" / "psi_official" / "baselines" / "QLearning"
sys.path.insert(0, str(QL_DIR))
sys.path.insert(0, str(GYM / "method" / "psi_official"))
os.chdir(QL_DIR)

import jax  # noqa: E402
import numpy as np  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import iql_pre  # noqa: E402

_orig_writer = iql_pre._write_reproduction_artifact


def _writer_with_curves(config, alg_name, env_name, outs):
    _orig_writer(config, alg_name, env_name, outs)
    path = os.environ.get("PSI_CURVES_JSON")
    if not path:
        return
    metrics = outs["metrics"]
    keys = sorted(k for k in metrics if k.startswith("test_") or k == "env_step")
    arrs = {k: np.asarray(jax.device_get(metrics[k]))[0] for k in keys}  # NUM_SEEDS == 1
    ref = arrs["test_returned_episode_extrinsic_returns"]
    # keep only the updates where a new greedy test evaluation was recorded
    idx = [0] + [i for i in range(1, len(ref)) if ref[i] != ref[i - 1]]
    curves = {k: [float(arrs[k][i]) for i in idx] for k in keys}
    curves["update_index"] = idx
    curves["num_updates"] = int(len(ref))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(curves, indent=1))
    print(f"Wrote {len(idx)} test-evaluation points to {path}")


iql_pre._write_reproduction_artifact = _writer_with_curves

if os.environ.get("PSI_NUM_PROXY_AGENTS"):
    _n_proxy = int(os.environ["PSI_NUM_PROXY_AGENTS"])
    _OrigAgent = iql_pre.IQLAgent

    def _global_agent(**kwargs):
        kwargs["num_proxy_agents"] = _n_proxy
        return _OrigAgent(**kwargs)

    iql_pre.IQLAgent = _global_agent
    print(f"GPSI patch: pre-policy embedding given to {_n_proxy} agents")


def main() -> None:
    overrides = sys.argv[1:]
    with initialize_config_dir(config_dir=str(QL_DIR / "config"), version_base=None):
        cfg = compose(config_name="config", overrides=overrides)
    config = OmegaConf.to_container(cfg)
    iql_pre.single_run(config)


if __name__ == "__main__":
    main()
