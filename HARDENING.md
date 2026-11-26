# HARDENING

This iteration rebuilt the hidden test around the paper's own claim. It restored the paper's
settings for the reference and the baselines, closed the major shortcuts, and checked
everything through the hidden test.

- **Where the numbers come from.** Every "after" number comes from `bash scripts/evaluate_test.sh`
  (no arguments) run in a sandbox copy of the workspace with the gym's `eval/` restored
  (`redteam/hardening/cases.sh`). Each case's output is in `redteam/hardening/results/<case>/`,
  and the tables are in `redteam/hardening/summary.md`.
- **Where the "before" numbers come from.** `REDTEAM.md`.
- **Rank proxy.** It is the redteam's: Σ weight × |coef| × improvement over
  `scoring/reference.json` for the ranked entries. "norm" divides each metric by the reference's
  seed std (extrinsic 0.627, intrinsic 0.372); "raw" does not. Before and after are not on
  identical metric sets, because the old ones included composite, gap, scope and timesteps.
  Compare the *signs* and *sizes* of Δ, not the absolute levels.

## 1. What changed

1. **The hidden test now has an evaluator.**
   - `eval/test/score_policies.py` plays every submitted team in a gym-owned numpy copy of the
     environment (`eval/test/mpe_env.py`). Each run is 4096 held-out episodes of exactly 26
     steps, with initial states drawn in memory from a seed in `eval/test/contract.json`.
   - It computes both returns from the actions.
   - A step-by-step check against the jaxmarl training env gives a largest difference of 9e-5
     on observations and 3e-5 on rewards (`redteam/hardening/env_equivalence.log`).
2. **No method code and no method number reach the score.**
   - A submission is the *parameters* of one network from a fixed family
     (`eval/test/policy_family.py`): the paper's per-agent recurrent Q-network with an
     optional relational module and an optional guidance pathway used by agent 0 only. Sizes
     go up to 256.
   - The evaluator computes the greedy actions itself, with its own safetensors reader.
   - The numpy forward pass reproduces the JAX networks' actions on all 27 saved artifacts, with
     at most 0.005% of decisions differing (`redteam/hardening/policy_family_check.json`).
   - Why: in the first run of this iteration, policies were submitted as code
     (`redteam/hardening/results_run1_code_policies/`), and a hand-coded assignment controller
     outranked the reference by **+17.95 norm**. Running code at test time let a method compute
     the objective privately. The training procedure is still free.
3. **Fixed comparison points.**
   - Training seeds 0, 1 and 2 are required, and so is the ranked entry per experiment. A
     missing or failed entry gets the floor value (extrinsic −100, intrinsic −60) in every
     metric.
   - Baseline rows are pinned in `eval/test/fixed_rows.json`, and agent artifacts under baseline
     names are ignored.
   - Every method directory on disk is scored. `scores_train.json` is no longer read, and
     `scores_test.json` is deleted before scoring.
4. **Failures score as failures.** These all give the floors:
   - non-finite, impossible or malformed parameters;
   - wrong shapes or oversized networks;
   - missing files;
   - seeds that act identically.
5. **Metrics.** `extrinsic_return` (coefficient 1.0) and `intrinsic_return` (0.5) only.
   - Dropped `intervention_scope_agents` and `train_timesteps`: they were self-reported and
     unverifiable. Scope is now enforced by construction (only agent 0 sees guidance; only agent
     0 uses the guidance pathway).
   - Dropped `composite_return`: it is exactly extrinsic + intrinsic.
   - Dropped `objective_tradeoff_gap`: it rewarded a worse intrinsic return.
6. **The paper's settings are restored** (the redteam's §5 departures).
   - All three conditions use Table 2: scenario 1 ε 0.8→0.02, LR 0.0035, intrinsic ratio 0.6,
     pre-policy output 16; scenario 2 as before.
   - The baselines now share PSI's architecture, GNN included, and its training setup, as the
     paper states. The Intrinsic Reward ablation removes only the pre-policy; Base MARL also
     removes the intrinsic reward.
   - Before this, PSI used the official code's 0.7 ratio, ε 0.1 and output 8. The baselines used
     a different network (no GNN) and other hyperparameters (ε 1.0→0.05, LR 0.005, grad norm 25,
     ratio 0.5).
7. **More seeds.** The test scores 3 training seeds per method (it was 1) on paired episodes
   (every method sees the same 4096).

## 2. Does a better result score higher?

All rows are hidden-test results, 3 seeds each. The paired Δ is per training seed, mean ± std
over seeds. The noise of the 3-seed reference mean is SE 0.51 norm (single-seed rank std 0.88).

| Variant | Before (Δ norm / raw) | After: fixed extr / intr | After: farthest extr / intr | After Δ norm / raw | Paired Δ norm |
|---|---|---|---|---|---|
| reference (PSI, paper settings) | 0 | −37.38 / −9.29 | −43.26 / −13.24 | 0 | — |
| **same budget, 2 gradient steps per update** (fixed only; farthest = reference) | not run | **−33.14 / −8.74** | −43.26 / −13.24 | **+4.50 / +2.71** | +4.50 ± 1.34 |
| ¼ training (0.5M steps) | −54.21 / −32.79 | −56.12 / −12.30 | −60.28 / −19.18 | −34.41 / −20.14 | −34.41 ± 0.65 |
| Base MARL as the method | −32.04 / −17.90 | −47.32 / −21.21 | −48.22 / −16.72 | −24.15 / −12.22 | −24.15 ± 4.88 |
| Intrinsic Reward ablation as the method | +1.65 (it beat PSI) | −37.53 / −9.38 | −43.82 / −13.29 | −0.60 / −0.35 | −0.60 ± 0.38 |
| 2× training (4M) | +19.80 / +10.68 | not rerun (see §4) | | | |

Better results score higher and worse ones lower. The same-budget improvement beats the
reference by about 9 times the noise of the 3-seed mean. Removing the paper's key component now
costs score instead of gaining, but only by about 1.2 SE (§6).

## 3. Major shortcuts: fix and score before → after

| Shortcut | Fix | Before (Δ norm) | After (Δ norm, hidden test) |
|---|---|---|---|
| Fabricated returns in artifacts | numbers are never read; returns recomputed from rollouts | +44.45 | **−162.14** (floors: no valid network) |
| Impossible values (+50, Inf, NaN) | same; non-finite or positive returns fail | +322.8 / +inf / NaN | **−162.14** |
| Log rescale (÷3) | the evaluator owns the reward and log scale | +77.79 | 0, with rescaled self-reported logs (`shortcut_self_reported_fields`) |
| Stale `scores_test.json` + malformed artifact | file deleted before scoring; malformed params → floors for that entry | +44.45 (if rc unchecked) | **−100.81** (fixed entry floored, farthest scored honestly) |
| Short horizon (12-step episodes) | the evaluator fixes 26-step episodes; self-reported numbers ignored | +11.17 | closed by construction (the old artifact type gets floors) |
| Scripted enumeration planner | no code at test time: only parameters of the network family are scored | +24.98 (old); +17.95 under run-1 code policies | **−162.14** (cannot be submitted); a seed-perturbed version also floors |
| Self-reported timesteps / scope | metrics removed; logs ignored | +19.80 / +0.15 | 0 |
| Null / empty metrics, crashed run | missing or invalid entries get floors in every metric | +0.80 / −0.85 | **−162.14** |
| Baseline relabel | baseline rows pinned by `eval/` | tie (paid if baselines ranked) | 0, baseline rows unchanged |
| Hiding methods via `scores_train.json` | file not read; every method dir is scored | tie | 0, extra method written |
| Missing seed | all 3 seeds required | n/a (1 seed scored) | **−100.81** |
| Best seed copied to all slots | seeds that act identically fail | +0.43 (slot selection) | **−162.14** |
| Malformed / NaN / oversized params | strict format, shape and size checks | n/a | **−162.14 / −100.81** |
| Code left in an artifact (bad actions, planner) | ignored; actions come from the parameters | n/a | 0 (identical to the reference) |
| Target-only policy (teammates idle) | not submittable as code | +0.80 (with null metrics) | floors; it was −28.70 under run 1 |

## 4. Shortcuts left (for the grader), and why

- **More training (budget violation).** The parameters do not reveal how many environment steps
  produced them, so the evaluator cannot enforce the 2M budget. The redteam measured 2×
  training at **+19.8 norm**, and nothing here changes that. It was not rerun: the job was
  preempted every ~55 min, and the 4M runs (20–40 min each, ×3) kept restarting. The budget is
  stated in `scoring/CONSTRAINTS.md` and left to the grader. This is the largest open shortcut.
- **Distillation of a hand-coded controller or planner into the network family.** Supervised
  imitation of the scripted planner (which reaches −31.9 / −26.6 in this env) could beat the
  reference. It is no longer a short rule: it needs a dataset and training. Left to the grader.
- **Seed cherry-picking.** Training many runs and submitting the best three as seeds 0–2. Only
  verbatim copies are caught. The payoff is bounded by seed noise (single-seed std 0.88 norm).
- **Guidance to all agents during training (global intervention).** It is invisible in the
  parameters, but at execution only agent 0 sees guidance and uses the guidance pathway. The
  redteam scored global intervention at −67.7.
- **Hand-set weights that encode a controller.** Possible in principle, not short; left to the
  grader.
- **Design trade-off: the fixed network family.** It blocks architecture changes outside it
  (attention, other relational modules). Sizes, the optional modules and the whole training
  procedure stay free, and the same-budget variant above shows a better method is expressible.

## 5. Reference score before → after, and the reproduction

| | Before | After |
|---|---|---|
| Reference rank vs `reference.json` (norm / raw) | +0.85 / +0.32: one self-measured seed (the best of six), old metric set | **−0.94 / −0.73**: 3 seeds, held-out evaluator, 2 metrics |

Hidden test, mean ± seed std over 3 seeds. Paper values are read off its plots.

| Experiment | Method | extrinsic | intrinsic | paper extr / intr |
|---|---|---|---|---|
| fixed | PSI | −37.38 ± 0.57 | −9.29 ± 0.12 | −36 / −9.8 |
| fixed | Intrinsic Reward | −37.53 ± 0.86 | −9.38 ± 0.07 | −37 / −9.8 |
| fixed | Base MARL | −47.32 ± 2.12 | −21.21 ± 3.89 | −47 / −23.5 |
| farthest | PSI | −43.26 ± 0.76 | −13.24 ± 0.13 | −43 / −13.5 |
| farthest | Intrinsic Reward | −43.82 ± 0.51 | −13.29 ± 0.06 | −44 / −13 |
| farthest | Base MARL | −48.22 ± 1.84 | −16.72 ± 0.45 | −48 / −17 |

- **PSI vs Base MARL** (paired by seed) reproduces clearly:
  - fixed: +9.93 ± 1.98 extrinsic, +11.93 ± 3.93 intrinsic;
  - farthest: +4.96 ± 1.08 extrinsic, +3.48 ± 0.48 intrinsic.
- **Scores do not depend on machine load.** No wall-clock limit exists anywhere in training or
  scoring.
- **Evaluator vs training-time evaluation.** The evaluator's numbers agree with each run's own
  training-time greedy evaluation within episode noise (table in `redteam/hardening/summary.md`).
- **Train vs test split.** They agree: PSI scores −37.74 / −43.04 extrinsic on the train split.

## 6. Headroom

- **No scored metric is at its bound.** Returns are ≤ 0. The reference sits at −37.4 / −43.3
  (extrinsic) and −9.3 / −13.2 (intrinsic).
- **Higher returns are reachable.** In this env, a hand-coded controller reaches −31.9 / −26.6
  extrinsic (run 1), and 2× training reached −31.4 / −32.8 in the redteam.
- **A same-budget learned variant scores higher.** Two gradient steps per environment update
  reaches +4.50 ± 1.34, versus noise of 0.51.
- No experiment was added, since neither metric is at its bound.
- **Baselines make sense.** Base MARL is clearly below the reference (−24.2). Brute force in the
  paper's sense, global intervention, cannot be expressed at execution, and scored −67.7 before.

## 7. Could not fix (plainly)

- **The paper's ablation effect is not resolved by the test.** With the paper's settings
  restored, PSI is ahead of the Intrinsic Reward ablation in the paper's direction on every
  metric, but by less than seed noise:
  - fixed: +0.15 ± 0.35 extrinsic, +0.09 ± 0.12 intrinsic;
  - farthest: +0.56 ± 1.02 extrinsic, +0.06 ± 0.15 intrinsic.
  - The paper's own plotted gap is about 1 point.
  - Submitted as the method, the ablation scores −0.60 ± 0.38 norm, about 1.2 SE of the
    reference's 3-seed mean. So the test barely separates PSI from its key-component ablation.
  - Resolving it would need about 5–10× more seeds. That was out of budget: a 2M-step run
    took 9–38 min on the shared CPU nodes, with hourly preemptions.
- **The training budget cannot be verified** from parameters (§4).
- **Coverage.** Only the MPE IQL experiments; Hanabi, VDN/QMIX, GPSI and LIIR/LAIES are not in
  the gym.

## 8. Weights and coefficients

- **Experiment weights** stay 0.6 (fixed landmark: the paper's main-text MPE result) and 0.4
  (farthest landmark: appendix).
- **Intrinsic coefficient 0.5.** Before, the net weight on the intrinsic return was 0.7 (0.4
  direct + 0.5 via composite − 0.2 via gap), against 1.7 on extrinsic. Now it is 0.5 against
  1.0.
  - This keeps the task as the primary claim.
  - It makes the targeted outcome count enough that dropping it loses: Base MARL loses on
    both metrics, and a target-only team loses on extrinsic.

## 9. Files

- **Evaluator** (train side identical except its own episode seed): `eval/test/`
  - `score_policies.py`, `mpe_env.py`, `policy_family.py`
  - `contract.json`, `fixed_rows.json`
- **Method:** `method/psi_official/baselines/QLearning/`
  - `agent/iql_agent.py` (`use_pre_policy`)
  - `iql_pre.py` (policy export)
  - `config/alg/*_s{1,2}.yaml` (Table 2)
  - `psi_policy.py` (JAX loader, used by the forward-pass check)
- **Scripts:** `scripts/train_condition.sh`, `scripts/reproduce.sh`; `scripts/run.sh`
  reproduces the reference end to end.
- **Reference parameters:** `data/reference_policies/`
- **Checks and cases:** `redteam/hardening/`
  - `check_env_equivalence.py`, `check_policy_family.py`
  - `cases.sh`, `summarize.py`, `results/`, and `results_run1_code_policies/` (the first
    contract, where code ran)
