# Targets

Primary target: maximize `extrinsic_return` on `mpe_iql_fixed_landmark`, the cooperative Simple Spread task return.

Secondary target: maximize `intrinsic_return`, which measures the targeted agent's adherence to the fixed-landmark objective.

Constraint targets: keep `intervention_scope_agents` at one for targeted methods and do not improve results merely by increasing `train_timesteps`.
