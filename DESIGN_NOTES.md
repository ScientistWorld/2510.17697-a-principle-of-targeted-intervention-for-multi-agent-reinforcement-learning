# Train/Test Evaluation Design Notes

## Checks performed

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` for train/test copy-paste failures. Train invokes `eval/train/score_mpe_slice.py` and writes `scoring/scores_train.json`; test invokes `eval/test/score_mpe_slice.py` and writes `scoring/scores_test.json`.
- Checked that the train and test scorers read existing `checkpoints/` JSON artifacts and do not import or execute `method/` code.
- Checked for train/test cross-imports. None were found. The test scorer only reads `scoring/scores_train.json` to require the same experiment/method set, which is a method-set guard rather than a metric leak.
- Checked for forbidden paper-agreement metric names and wall-clock/runtime metrics in the train/test design. None were found.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both evaluate scripts and parsed `scoring/reference.json` as JSON.

## Changes made

- Added `composite_return` to both train and test scorers, sourced from each artifact's `test_returned_episode_mixed_returns`. This directly rewards simultaneous progress on the cooperative and targeted objectives.
- Added `objective_tradeoff_gap = intrinsic_return - extrinsic_return` to both slice scorers, with lower better. This gives the gym a visible penalty for methods that improve the secondary target by allowing the cooperative task return to lag badly.
- Updated `scoring/reference.json` to include the two new metrics in both MPE experiments.
- Reduced the standalone `intrinsic_return` coefficient from `0.5` to `0.4` and added `composite_return` with coefficient `0.5`, so the visible score puts more weight on the paper's combined objective rather than rewarding secondary-objective gaming in isolation.
- Increased the `intervention_scope_agents` penalty from `-0.1` to `-0.15`, since the paper's claim is specifically about targeted rather than global intervention.
- Added required metric descriptions for every nonzero metric in `scoring/reference.json`.

## Runtime concerns for the runner iteration

- The current split is still a seed-rank split over available artifacts. It is useful against seed overfit, but it cannot detect shortcuts that generalize across the same artifact metrics while changing the underlying rollout procedure. If future artifacts add per-episode or per-target breakdowns, the held-out slice should stratify by target/difficulty as well.
- The held-out test scorer requires at least two distinct seeded artifacts unless its debug flag is used. The runner should ensure future methods write at least two seed-specific JSON artifacts under `checkpoints/seed_*/`.
- `objective_tradeoff_gap` depends on the return scales staying comparable to the existing MPE artifact contract. If a future method changes reward normalization, both train and test scores may look artificially different; this should be treated as an output-contract violation unless the method reports compatible unnormalized returns.
