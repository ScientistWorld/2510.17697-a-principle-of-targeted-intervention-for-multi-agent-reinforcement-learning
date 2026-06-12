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
- Validated the packaged gym with `python validate.py --compare`.

## Results Achieved

Core claim reproduced on MPE Simple Spread fixed-target landmark with IQL at the paper's 2,000,000 timestep setting:

| Method | Extrinsic return | Intrinsic return | Intervened agents |
|---|---:|---:|---:|
| Base MARL IQL | -46.26 | -24.29 | 0 |
| Intrinsic Reward IQL | -36.13 | -9.89 | 1 |
| PSI IQL | -35.91 | -9.73 | 1 |

PSI improves the shared task return and targeted-objective return relative to Base MARL, and is slightly better than the intrinsic-reward-only ablation while using the same single-agent intervention scope.

Additional MPE Simple Spread farthest-landmark scenario with IQL at the same 2,000,000 timestep setting:

| Method | Extrinsic return | Intrinsic return | Intervened agents |
|---|---:|---:|---:|
| Base MARL IQL | -46.26 | -15.51 | 0 |
| Intrinsic Reward IQL | -41.67 | -13.08 | 1 |
| PSI IQL | -43.02 | -13.22 | 1 |

PSI reproduces the paper's plotted PSI value closely and improves both returns relative to Base MARL in this additional scenario. On this single seed, the intrinsic-reward-only ablation is stronger than PSI; follow-up independent-seed jobs are staged to reduce sensitivity to one random key.

## What Remains

- A new job is staged to run an additional independent seed for the full two-scenario MPE IQL benchmark. The evaluator now averages the canonical artifacts with any `checkpoints/seed_*/` artifacts that are present.
- Higher milestones after that would require adding more paper settings such as VDN/QMIX backbones, GPSI intervention-scope comparisons, or Hanabi tasks.
- GPU execution is not currently used because the available JAX CUDA plugin fails to load in the container; CPU execution is validated and produced the core result.

## Issues Encountered

- The paper reports MPE results as plots, not exact tables. `scoring/reference.json` uses rounded final values read from Appendix Figure 8; an earlier rough transcription used initial-condition-scale values for two curves and was corrected after validation flagged the mismatch.
- First compute job completed the first Base MARL training run but failed while exporting artifacts because the official JAX scan body returned `None` instead of metrics. The artifact hook now collects the metrics dictionary from the scan.
- The test node reported a CUDA JAX plugin executable-stack error and fell back to CPU. The wrapper now sets `JAX_PLATFORMS=cpu` by default so the reproduction remains stable; this changes execution hardware only, not the MARL procedure.
- The farthest-landmark single-seed run supports PSI over Base MARL but not over the intrinsic-reward ablation. This is being followed up with a multi-seed run rather than treated as final evidence for stronger ablation claims.
- A three-vectorized-seed CPU run timed out after 3600 seconds before the first condition wrote an artifact. The follow-up plan keeps the paper-scale timestep setting but runs one seed per job and aggregates completed seed artifacts in evaluation.

## Deviations from Paper

- None in the algorithm for the MPE IQL reproductions. The official authors' code is used with an added artifact writer.
- Execution used CPU JAX rather than GPU JAX because the container's CUDA plugin failed to load on the test node. This changes runtime only, not the training procedure or hyperparameters.
