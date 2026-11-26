#!/usr/bin/env python3
"""Fail fast if the smoke evaluation is broken (run inside the job)."""
import json
import math
import sys
from pathlib import Path

sm = Path(sys.argv[1])
ok = True
for split in ("test", "train"):
    s = json.loads((sm / f"scores_{split}.json").read_text())
    fails = s["metadata"]["failures"]
    if fails:
        print(split, "FAILURES", json.dumps(fails)); ok = False
    for exp, payload in s["experiments"].items():
        for name, row in payload["results"].items():
            vals = [row[m] for m in ("extrinsic_return", "intrinsic_return")]
            print(split, exp, name, vals)
            if not all(math.isfinite(v) for v in vals):
                ok = False
    fixed = s["experiments"]["mpe_iql_fixed_landmark"]["results"].get("scripted", {}).get("extrinsic_return")
    far = s["experiments"]["mpe_iql_farthest_landmark"]["results"].get("scripted", {}).get("extrinsic_return")
    print(split, "scripted planner extrinsic fixed/farthest:", fixed, far, "(jaxmarl env, 512 eps: -31.8 / -27.1)")
    if fixed is None or far is None or not (-38 < fixed < -26) or not (-33 < far < -21):
        print("scripted planner out of the expected range: env dynamics/reward scale suspect"); ok = False
for p in sorted(sm.glob("ckpt/*/*/seed_0/train_info.json")):
    tr = json.loads(p.read_text())["final_training_time_greedy_eval"]
    print("training-time", p.parent.parent.name, tr.get("test_returned_episode_extrinsic_returns"), tr.get("test_returned_episode_intrinsic_returns"))
print("SMOKE", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
