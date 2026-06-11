# Problem Definition

The task is cooperative multi-agent reinforcement learning with an additional desired outcome for one designated agent. Agents must still solve the shared environment objective, while the targeted agent should also satisfy a secondary behavioral objective.

The minimum benchmark in this workspace uses MPE Simple Spread with three agents and three landmarks. The primary objective is standard cooperative coverage of landmarks while avoiding collisions. The secondary objective assigns the targeted agent a fixed landmark and measures whether it moves toward that landmark during the episode.

A valid submission may use any learning method, but it must output the same artifact format consumed by `scripts/evaluate.sh`: JSON files under `checkpoints/` containing final greedy-evaluation returns. The evaluator does not import from `method/`.
