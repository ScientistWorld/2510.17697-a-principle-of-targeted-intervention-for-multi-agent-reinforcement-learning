# Progress

## What Works

- Read the paper and identified the core reproducible experiment: MPE Simple Spread fixed-target landmark with IQL.
- Vendored the authors' official PSI/JaxMARL implementation into `method/psi_official`.
- Added JSON artifact export to the official IQL entrypoint without changing the learning algorithm.
- Added reusable scripts for Base MARL, Intrinsic Reward ablation, PSI, evaluation, downloads, and end-to-end reproduction.

## Results Achieved

No compute job has completed yet. `scoring/scores.json` will be produced by `scripts/evaluate.sh` after training artifacts exist.

## What Remains

- Run the first MPE IQL job for Base MARL, Intrinsic Reward, and PSI.
- Inspect `scoring/scores.json` and compare against `scoring/reference.json`.
- If the first run is unstable or too slow, adjust only scale parameters while preserving the paper's procedure.

## Issues Encountered

- The paper reports MPE results as plots, not exact tables. `scoring/reference.json` uses approximate final plotted values and documents that deviation.
- First compute job completed the first Base MARL training run but failed while exporting artifacts because the official JAX scan body returned `None` instead of metrics. The artifact hook now collects the metrics dictionary from the scan.
- The test node reported a CUDA JAX plugin executable-stack error and fell back to CPU. The wrapper now sets `JAX_PLATFORMS=cpu` by default so the reproduction remains stable; this changes execution hardware only, not the MARL procedure.

## Deviations from Paper

- None in the algorithm for the minimum MPE IQL reproduction. The official authors' code is used with an added artifact writer.
