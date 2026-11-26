# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-11 23:49] - method_runs
- Official PSI/JaxMARL code runs end-to-end and exports method artifacts.

### [2026-06-11 23:58] - core_claim
- Completed the paper-scale MPE IQL fixed-landmark reproduction on a compute job.
- `scripts/evaluate.sh` wrote `scoring/scores.json`, and `python validate.py --compare` passed.

### [2026-06-12 00:19] - core_claim_plus
- Completed the paper-scale MPE IQL farthest-landmark scenario on a compute job.
- Strict evaluation now includes both declared MPE IQL experiments and passes `python validate.py --compare`.

### [2026-06-12 01:30] - core_claim_plus
- A three-vectorized-seed CPU follow-up timed out at the scheduler's 3600 second limit before writing a new artifact.
- Switched follow-up reproduction to independent one-seed jobs with evaluator aggregation over completed seed artifacts.

### [2026-06-12 02:13] - core_claim_plus
- Completed independent seed 1 for all fixed-landmark and farthest-landmark MPE IQL conditions.
- Strict evaluation now reports two-seed aggregates and passes `python validate.py --compare`.

### [2026-06-12 03:00] - core_claim_plus
- Completed independent seed 2 for all fixed-landmark and farthest-landmark MPE IQL conditions.
- Strict evaluation now reports three-seed aggregates for both MPE IQL experiments and passes `python validate.py --compare`.

### [2026-06-12 03:24] - core_claim_plus
- Prepared the official VDN PSI entrypoint for artifact export and added evaluator discovery for VDN MPE experiments.
- Planned a one-seed VDN expansion job; milestone was not advanced because no VDN artifacts were validated.

### [2026-06-12 03:29] - core_claim_plus
- Final verification confirmed the validated gym is the two-scenario, three-seed MPE IQL reproduction.
- VDN expansion scripts remain available but are not included in the current scored milestone because no VDN artifacts are present in `scores.json`.

### [2026-06-12 16:00] - core_claim_plus
- Prepared a follow-up compute job for one full VDN seed using the official PSI VDN entrypoint over the two MPE scenarios.
- Milestone remains `core_claim_plus` until the VDN artifacts are produced and validated.

### [2026-06-12 17:00] - core_claim_plus
- Final verification confirmed the current gym remains the validated two-scenario, three-seed MPE IQL reproduction.
- The attempted VDN expansion timed out before producing validated artifacts, so it is not included in `scoring/scores.json` and the milestone remains `core_claim_plus`.

### [2026-11-26] - core_claim_plus (hardening, final iteration)
- Restored the paper's Table 2 settings for PSI and the baselines (same architecture and training setup), with 3 seeds per condition. PSI > Base MARL reproduces clearly in both scenarios. PSI ≥ Intrinsic Reward holds in the paper's direction, within seed noise.
- The hidden test now plays submitted network parameters in a gym-owned environment copy and computes every score itself. See HARDENING.md.
