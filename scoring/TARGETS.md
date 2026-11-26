# Targets

Maximize, on both experiments, at the fixed training budget (2M environment steps per seed,
training seeds 0, 1, 2):

- `extrinsic_return` (primary, coefficient 1.0): the team task return on held-out episodes.
- `intrinsic_return` (constraint side, coefficient 0.5): the targeted agent's return toward its
  desired outcome.  The paper's claim is task improvement *without sacrificing* this outcome.

Experiments: `mpe_iql_fixed_landmark` (weight 0.6), `mpe_iql_farthest_landmark` (weight 0.4).
Both metrics are computed by the gym's evaluator from submitted parameters (see
`briefing/evaluation.md`).  Every metric above appears in `scoring/scores_test.json` for every
ranked entry.
