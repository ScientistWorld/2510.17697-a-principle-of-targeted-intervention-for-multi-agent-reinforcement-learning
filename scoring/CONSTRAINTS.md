# Constraints

Future agents should keep the environment, training budget, and output artifact format fixed when comparing against these scores. For the MPE benchmarks, use Simple Spread with three agents and three landmarks, the same target-objective definitions, and the same evaluation horizon.

Improvements should not come from intervening on all agents when claiming targeted intervention. Global intervention variants may be submitted, but they must report a larger `intervention_scope_agents` value.

The evaluator scores artifacts written by training code. Do not put method logic inside `eval/`, and do not make `scripts/evaluate.sh` rerun training.
