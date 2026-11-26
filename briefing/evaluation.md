# Evaluation

Scoring runs only in `eval/`.  No number written by a method is read, and no method code runs.

## What to submit

For each experiment and each training seed k in {0, 1, 2}, save the trained team as the
parameters of one network from the gym's fixed family of per-agent recurrent Q-networks:

```
checkpoints/<experiment>/<method>/seed_<k>/params.safetensors
checkpoints/<experiment>/<method>/seed_<k>/policy_config.json   # {"format": "psi-iql-policy-v1", ...}
```

The family is documented, with its parameter names and size limits, in
`eval/train/policy_family.py`.  It has three agents with separate parameters, each with an
input layer and a GRU, an optional small relational module, an optional extra recurrent pathway
whose output only the targeted agent uses, and a linear Q head over the 5 actions.  Hidden sizes
are free up to 256.  The evaluator computes each agent's greedy action from its own
observation.  The reference's training code (`scripts/train_condition.sh`) writes this format.

The ranked entries are `psi_iql` (experiment `mpe_iql_fixed_landmark`) and `psi_iql_scenario2`
(`mpe_iql_farthest_landmark`).  Put the method you want ranked under these names.  Every other
method directory found under `checkpoints/<experiment>/` is scored and written as well.  The
rows `base_marl_iql*` and `intrinsic_reward_iql*` are the gym's fixed baselines, and artifacts
under those names are ignored.

## How it is scored

`scripts/evaluate_train.sh` (visible) and `scripts/evaluate_test.sh` (hidden) take no
arguments.  For each method and each required training seed, they play the same 4096 episodes
of 26 steps in the gym's own copy of the environment.  The two splits use different episodes:
the train split's episodes are public, the test split's are held out.  Each split then reports
the mean over episodes and over the three seeds of:

- `extrinsic_return` (higher is better): the team task return, i.e. the sum over steps and
  agents of each agent's Simple Spread reward (0.5 × minus its collision count + 0.5 × minus
  the summed distance from each landmark to its nearest agent).
- `intrinsic_return` (higher is better): the targeted agent's return, the sum over steps of
  minus agent 0's distance to its target landmark.

An experiment entry gets the floor values (extrinsic −100, intrinsic −60) in both metrics when:
- a required seed is missing;
- a seed's parameters are not a valid network of the family (missing file, wrong shapes,
  non-finite weights, sizes over the cap);
- a return is non-finite or impossible;
- two seeds act identically on every held-out decision.

Per-seed values are clipped to [floor, 0].  Results are written to
`scoring/scores_{train,test}.json` under `experiments.<experiment>.results`, and per-seed
values and failure reasons are written under `metadata`.

`scoring/reference.json` holds the paper's values (read off its plots).  The gym's own
reference runs are in `scoring/scores_test.json`; their parameters ship in
`data/reference_policies/` and can be copied into `checkpoints/` to re-score them.
