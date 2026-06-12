# Evaluation

Evaluation reads JSON artifacts from `checkpoints/` and writes `scoring/scores.json`. Each artifact contains final greedy-evaluation returns for one method and scenario. The evaluator does not import training code and can score any method that writes the same artifact format.

The validated experiments are:

- `mpe_iql_fixed_landmark`: three-agent MPE Simple Spread with a fixed target landmark for the selected agent.
- `mpe_iql_farthest_landmark`: the same environment with a dynamic target equal to the landmark farthest from the selected agent's teammates.

Metrics:

- `extrinsic_return`: greedy policy return for the shared cooperative task. Higher is better, even though returns are usually negative.
- `intrinsic_return`: greedy policy return for the selected agent's secondary objective. Higher is better.
- `composite_return`: sum of the shared-task and secondary-objective evaluation returns. Higher is better.
- `objective_tradeoff_gap`: difference between secondary-objective and shared-task returns. Lower is better because a large gap indicates that one objective is being satisfied while the other remains much worse.
- `intervention_scope_agents`: number of agents receiving explicit secondary-objective guidance. Lower is better as a constraint because the benchmark targets a selected-agent intervention rather than a global intervention.
- `train_timesteps`: environment timesteps processed during training. Lower is better as a resource constraint.

The paper reports most final values in plots rather than tables. `scoring/reference.json` therefore records approximate plotted end values for the reproduced MPE comparisons and labels them as approximate.
