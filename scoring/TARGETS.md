# Targets

Primary target: maximize `extrinsic_return` on the MPE Simple Spread experiments, the cooperative task return.

Secondary target: maximize `intrinsic_return`, which measures the targeted agent's adherence to the experiment's additional desired outcome.

Combined target: maximize `composite_return`, which captures simultaneous progress on the cooperative task and the selected-agent objective.

Experiments:

- `mpe_iql_fixed_landmark`: one selected agent is guided toward a predetermined landmark.
- `mpe_iql_farthest_landmark`: one selected agent is guided toward the landmark farthest from its teammates.

Constraint targets: keep `intervention_scope_agents` at one for targeted methods, keep `objective_tradeoff_gap` small, and do not improve results merely by increasing `train_timesteps`.
