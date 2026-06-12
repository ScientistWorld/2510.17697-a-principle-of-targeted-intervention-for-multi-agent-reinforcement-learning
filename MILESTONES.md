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
