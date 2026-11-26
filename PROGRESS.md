# Progress

## Current Milestone

`core_claim_plus`

## Continuation Audit

- Implementation authenticity: passed. The vendored authors' JAX/JaxMARL code implements PSI with a pre-policy module, augmented intrinsic-objective signal, one-agent intervention mask, graph features, and IQL value learning.
- Evaluation honesty: passed. `scripts/evaluate.sh` calls `eval/score_mpe.py`, which does not import from `method/` and only converts generated checkpoint JSON artifacts into `scoring/scores.json`.
- Deliverables: passed. Briefing, scoring targets/constraints/direction, scripts, environment setup, and validation are present for the minimum MPE IQL benchmark.
- Follow-up audit issue: the benchmark now declares the MPE farthest-landmark target, but the corresponding artifacts have not been generated yet. `eval/score_mpe.py` now fails by default when target artifacts are missing, with an explicit partial mode reserved for local audits.
- The follow-up job generated the farthest-landmark artifacts and strict evaluation now covers both declared MPE IQL experiments.

## What Works

- Read the paper and identified the core reproducible experiment: MPE Simple Spread fixed-target landmark with IQL.
- Vendored the authors' official PSI/JaxMARL implementation into `method/psi_official`.
- Added JSON artifact export to the official IQL entrypoint without changing the learning algorithm.
- Added reusable scripts for Base MARL, Intrinsic Reward ablation, PSI, evaluation, downloads, and end-to-end reproduction.
- Completed the core MPE IQL reproduction job and wrote `scoring/scores.json`.
- Completed the MPE IQL farthest-landmark extension and regenerated `scoring/scores.json` with both experiments.
- Completed two additional independent seeds for all six MPE IQL conditions; evaluation now averages the canonical seed with `checkpoints/seed_1/` and `checkpoints/seed_2/`.
- Prepared a VDN expansion using the official PSI VDN entrypoint, with artifact export and evaluator routing for separate VDN fixed-landmark and farthest-landmark experiments.
- Validated the packaged gym with `python validate.py --compare`.
- Attempted one full paper-scale VDN seed across the same two MPE scenarios. The job timed out before producing validated artifacts, so the current validated milestone and scored results remain the two-scenario, three-seed MPE IQL reproduction.

## Results Achieved

Core claim reproduced on MPE Simple Spread fixed-target landmark with IQL at the paper's 2,000,000 timestep setting. Current scores average the canonical seed plus independent seeds 1 and 2:

| Method | Extrinsic return | Intrinsic return | Intervened agents |
|---|---:|---:|---:|
| Base MARL IQL | -45.52 | -21.38 | 0 |
| Intrinsic Reward IQL | -36.06 | -9.34 | 1 |
| PSI IQL | -36.32 | -9.17 | 1 |

PSI improves the shared task return and targeted-objective return relative to Base MARL while using the same single-agent intervention scope as the intrinsic-reward baseline. In the three-seed aggregate, PSI has the strongest targeted-objective return but is slightly below the intrinsic-reward-only ablation on shared task return.

Additional MPE Simple Spread farthest-landmark scenario with IQL at the same 2,000,000 timestep setting:

| Method | Extrinsic return | Intrinsic return | Intervened agents |
|---|---:|---:|---:|
| Base MARL IQL | -45.52 | -15.25 | 0 |
| Intrinsic Reward IQL | -43.84 | -13.11 | 1 |
| PSI IQL | -43.14 | -13.07 | 1 |

PSI reproduces the paper's plotted PSI value closely and improves both returns relative to Base MARL in this additional scenario. In the three-seed aggregate, PSI also beats the intrinsic-reward-only ablation on both reported returns for the farthest-landmark scenario.

## What Remains

- Higher milestones would require adding more paper settings such as VDN/QMIX backbones, GPSI intervention-scope comparisons, or Hanabi tasks.
- VDN runner scripts are present for a possible future expansion, but the attempted VDN job timed out and no VDN artifacts are part of the validated `scores.json` baseline.
- GPU execution is not currently used because the available JAX CUDA plugin fails to load in the container; CPU execution is validated and produced the core result.
- The VDN expansion attempt ran on CPU through the same official PSI code path but hit the one-hour job timeout. Train/test split scoring remains defined for the validated IQL artifacts and requires at least two distinct seed artifacts for any future VDN split.

## Issues Encountered

- The paper reports MPE results as plots, not exact tables. `scoring/reference.json` uses rounded final values read from Appendix Figure 8; an earlier rough transcription used initial-condition-scale values for two curves and was corrected after validation flagged the mismatch.
- First compute job completed the first Base MARL training run but failed while exporting artifacts because the official JAX scan body returned `None` instead of metrics. The artifact hook now collects the metrics dictionary from the scan.
- The test node reported a CUDA JAX plugin executable-stack error and fell back to CPU. The wrapper now sets `JAX_PLATFORMS=cpu` by default so the reproduction remains stable; this changes execution hardware only, not the MARL procedure.
- The farthest-landmark single-seed run supports PSI over Base MARL but not over the intrinsic-reward ablation. This is being followed up with a multi-seed run rather than treated as final evidence for stronger ablation claims.
- A three-vectorized-seed CPU run timed out after 3600 seconds before the first condition wrote an artifact. The follow-up plan keeps the paper-scale timestep setting but runs one seed per job and aggregates completed seed artifacts in evaluation.
- Independent seeds 1 and 2 completed successfully within the CPU time limit. The three-seed aggregate supports PSI over Base MARL in both scenarios and over the intrinsic-reward-only ablation on both returns in the farthest-landmark scenario. On fixed-landmark shared task return, PSI remains slightly below the intrinsic-reward-only ablation while retaining better targeted-objective return.
- The held-out split scorers now recognize both `seed_N/` and `vdn_seed_N/` artifact directories, so a later two-seed VDN expansion can be split without changing evaluator semantics.

## Deviations from Paper

- None in the algorithm for the MPE IQL reproductions. The official authors' code is used with an added artifact writer.
- Execution used CPU JAX rather than GPU JAX because the container's CUDA plugin failed to load on the test node. This changes runtime only, not the training procedure or hyperparameters.

## Hardening iteration (2026-11-26)

See `HARDENING.md`.  In short:
- **Scoring.** Scores now come from the gym's own rollouts of submitted parameters
  (held-out episodes, 3 required training seeds, fixed horizon, failure → floor values).
- **Settings.** Baselines share PSI's architecture and Table 2 hyperparameters.
- **Results (hidden test, 3 seeds).**

  | Experiment | PSI | Intrinsic Reward | Base MARL |
  |---|---|---|---|
  | fixed landmark | −37.38 / −9.29 | −37.53 / −9.38 | −47.32 / −21.21 |
  | farthest landmark | −43.26 / −13.24 | −43.82 / −13.29 | −48.22 / −16.72 |

  Each cell is extrinsic / intrinsic return.
- **Variants.** A same-budget variant (2 gradient steps per update) scores higher (+4.5 norm).
- **Shortcuts.** All shortcuts except the training budget, distillation and seed cherry-picking
  now score the floor or tie.
