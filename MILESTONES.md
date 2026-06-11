# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-11 23:03] - none
- Read the paper and extracted the PSI method, MPE fixed-landmark setup, baselines, metrics, and hyperparameters.
- Vendored the official PSI implementation and prepared scripts for the first compute job.

### [2026-06-11 23:25] - none
- First compute job reached the official Base MARL training loop but failed after training while exporting metrics.
- Patched the JAX scan to return metrics for artifact scoring and prepared a CPU-mode rerun to avoid the observed CUDA plugin loader issue.

### [2026-06-11 23:48] - core_claim
- Ran the official MPE fixed-landmark IQL pipeline for Base MARL, Intrinsic Reward ablation, and PSI at 2,000,000 timesteps.
- PSI achieved extrinsic return -35.91 vs Base MARL -46.26 and Intrinsic Reward -36.13.
- PSI achieved intrinsic return -9.73 vs Base MARL -24.29 and Intrinsic Reward -9.89 with one intervened agent.
