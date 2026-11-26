# Train/Test Evaluation Design (final)

- **Same code, different episodes.**
  - Both splits use the same scorer, network family and environment copy (`eval/train/` and
    `eval/test/` are independent copies with no cross-imports).
  - They differ only in the episode seed: public for train, held out for test.
  - Both score every method directory under `checkpoints/<experiment>/`, with training seeds
    0–2 and 4096 episodes of 26 steps.
- **Nothing method-written is trusted.**
  - The evaluator loads parameters into its own numpy implementation of the network family and
    computes the actions and returns itself.
  - Method code never runs in scoring, and no method number is read.
- **Fixed comparison points.**
  - The ranked entries (`psi_iql`, `psi_iql_scenario2`) are required. Missing or failed entries
    get the floor values (extrinsic −100, intrinsic −60).
  - Baseline rows are pinned in `eval/{train,test}/fixed_rows.json` from the gym's reference
    baseline runs.
- **Scored metrics.** `extrinsic_return` (coefficient 1.0) and `intrinsic_return` (0.5).
  Scope and budget are not metrics: scope is enforced by the observation interface and the
  family, and the budget is a grader-checked constraint.
- **Hardening.** See `HARDENING.md` for the shortcut cases and the noise analysis.
