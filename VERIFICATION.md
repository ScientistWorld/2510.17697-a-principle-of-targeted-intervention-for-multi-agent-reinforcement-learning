> **Superseded (2026-11-26):** this report describes the earlier evaluator, which read numbers from method-written JSON. The final gym scores submitted parameters in a gym-owned environment copy. See `HARDENING.md` and `DESIGN_NOTES.md`.

# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with a validated MPE Simple Spread reproduction for two target-objective scenarios and three IQL seeds. The milestone is justified: `scripts/evaluate.sh` scores generated JSON artifacts, `python validate.py --compare` passes, and reproduced returns are numerically close to the paper's approximate plotted results.

The most recent VDN expansion attempt timed out before producing validated artifacts. It is not present in `scoring/scores.json`, so it does not affect the current milestone.

## Issues Found

- Minor: `action.yaml` still requested a VDN expansion job even though this turn is final verification.
- Minor: `scripts/run.sh` still pointed at the timed-out VDN expansion job.
- Cosmetic: generated Python cache directories and local container image/overlay artifacts were present in the working tree.

## Fixes Applied

- Set `action.yaml` to `action: done` with milestone `core_claim_plus`.
- Reset `scripts/run.sh` to the lightweight final validation command: evaluate existing artifacts and compare scores.
- Updated progress, checklist, and milestone notes to state that the VDN attempt timed out and is excluded from scored results.
- Removed generated `__pycache__/`, `eval/**/__pycache__/`, and ignored local container image/overlay files.

## Final Judgment

The workspace is ready to serve as a research gym for the reproduced scope. Improve-mode agents can use the official method implementation and scripts; from-scratch agents can use the problem/evaluation/data/scoring contracts without importing or seeing method code. The main limitation is coverage: the validated score set covers MPE IQL fixed-landmark and farthest-landmark scenarios, not the paper's full VDN/QMIX/Hanabi suite.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: validated scores cover two MPE IQL scenarios only.
