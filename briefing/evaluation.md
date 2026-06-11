# Evaluation

Evaluation reads method artifacts from `checkpoints/` and writes `scoring/scores.json`. The minimum experiment is `mpe_iql_fixed_landmark`, matching the paper's fixed-target MPE setting with an IQL backbone.

Metrics:

- `extrinsic_return`: greedy policy return for the shared MPE task. Higher is better, even though returns are usually negative.
- `intrinsic_return`: greedy policy return for the targeted agent's secondary objective. Higher is better.
- `intervention_scope_agents`: number of agents receiving an explicit intervention or secondary-objective module. Lower is better as a constraint because the paper's claim is targeted rather than global intervention.
- `train_timesteps`: environment timesteps processed during training. Lower is better as a resource constraint.

The paper reports most final values in plots rather than tables. `scoring/reference.json` therefore records approximate plotted end values for the reproduced MPE comparison and labels them as approximate.
