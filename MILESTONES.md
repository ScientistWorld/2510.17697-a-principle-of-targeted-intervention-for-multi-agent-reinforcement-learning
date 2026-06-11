# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-11 00:00] - core_claim
- Ran the authors' PSI implementation on the MPE Simple Spread fixed-landmark IQL setting at 2,000,000 timesteps.
- Reproduced the central claim on this setting: targeted PSI improves both task return and fixed-landmark intrinsic return over Base MARL, while using a single intervened agent.
- Verified the reusable evaluation pipeline with `python validate.py --compare`; separation and score structure checks pass.

## Stop Justification
- Completed at milestone `core_claim`. Higher milestones would require adding further backbones or Hanabi settings, but the packaged environment now supports the paper's core targeted-intervention claim.
