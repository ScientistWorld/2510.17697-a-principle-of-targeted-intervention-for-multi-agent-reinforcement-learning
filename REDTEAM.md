# REDTEAM: does this gym reward better research?

Gym: PSI (targeted pre-strategy intervention) on MPE Simple Spread, IQL backbone, two experiments
(`mpe_iql_fixed_landmark`, weight 0.6; `mpe_iql_farthest_landmark`, weight 0.4).
Every number below comes from `bash scripts/evaluate_test.sh` (no arguments). It was run inside a
copy of the workspace that `redteam/common/lib.sh` builds: the gym's `eval/` and
`evaluate_test.sh` are put back, the method's artifacts are placed as an agent would leave them,
and the agent's own `evaluate_train.sh` is run first. Each folder `redteam/<name>/` has its
`run.sh`, `scores_test.json`, `rank.json` and logs. `redteam/summary.md` lists every run.

## Read this first

1. **The hidden test has no evaluator. It averages numbers the method writes itself.**
   `eval/test/score_mpe_slice.py` reads `metrics.test_returned_episode_*_returns`,
   `intervention_scope_agents` and `config.TOTAL_TIMESTEPS` from JSON files under `checkpoints/`.
   It never loads a policy and never runs an episode. Those returns are measured by the method's
   own code, in its own copy of the environment (`method/psi_official/jaxmarl`), on its own episodes.
   - **The "test" split is a seed split the agent controls.** It is every odd-ranked `seed_*`
     folder the agent writes.
   - **The set of scored methods is also agent-controlled.** It is taken from the agent-written
     `scoring/scores_train.json`.

   So every number in `scores_test.json` can be set by the agent. Fabricated, impossible
   (+50, Infinity, NaN) and rescaled returns are all accepted (table below).
2. **The reproduced method does not beat its main ablation in the direction the paper reports.**
   - **PSI beats Base MARL** in both experiments, as the paper reports.
   - **PSI does not beat the Intrinsic Reward ablation** (pre-policy removed), which the paper
     reports it does (paper plots: fixed −36.0 vs −37.0; farthest −43 vs −44). Over six seeds
     (0–5) the extrinsic return is:

     | Experiment | PSI | Ablation |
     |---|---|---|
     | Fixed landmark | −36.51 ± 0.44 | −35.71 ± 0.78 |
     | Farthest landmark | −43.57 ± 1.36 | −43.32 ± 1.80 |

   - **Removing the key idea does not lower the score.** Scored as the submitted method, the
     ablation's mean rank is **1.65 higher** than PSI's.
3. **Better results score higher only along the training-budget axis.**
   - Twice the training scores **+19.8**; a quarter of the training scores **−54.2**; removing all
     intervention scores −32.0. Those move in the right direction.
   - **The paper's contribution is invisible to the test**: removing the pre-policy is a tie or a
     gain (point 2).
   - **The training budget is not a real constraint.** `train_timesteps` has coefficient −1e-6.
     Once each metric is divided by its spread across attempts, doubling the budget costs
     essentially nothing (2.0 points before normalization).
4. **A non-learning brute force beats the reference by +25.0.** It enumerates the 3! agent→landmark
   assignments at every step and steers with a hand-coded controller. With three agents, three
   landmarks and full observability, the test is too small to require the paper's method.

## How "rank" is estimated here

The real rank sums |coefficient| × improvement over `scoring/reference.json` (in each metric's
better direction), divides each by that metric's spread across future attempts, and weights by
experiment. That spread is unknown, so `redteam/common/rank.py` reports two proxies:

- **norm** divides by the reference's seed standard deviation for the return metrics (seeds 0–2,
  pooled; `common/scales.json`), by 1 agent for scope, and by 1e6 steps for timesteps.
- **raw** does not divide at all.

The ranked entries are assumed to be the proposed `psi_iql` / `psi_iql_scenario2`. Missing values
are skipped, as the rank does. "Δ" is the change against the gym's own test result (reference,
test slot = seed 2), which itself scores norm +0.85 / raw +0.32 against `reference.json`.

## 1. Do better results score higher?

All variants are the gym's own PSI code at the same seed (2) as the test slot, unless stated.

| Variant | Extrinsic fixed / farthest | Intrinsic fixed / farthest | Δ norm | Δ raw | Moves the right way? |
|---|---|---|---|---|---|
| reference (seed 2, 2M steps) | −36.60 / −42.39 | −8.99 / −12.85 | 0 | 0 | — |
| `variant_more_training_4M` (2× training) | −31.35 / −32.80 | −8.59 / −10.57 | **+19.80** | +10.68 | yes, higher |
| `variant_less_training_0p5M` (¼ training) | −55.22 / −60.26 | −11.92 / −19.69 | **−54.21** | −32.79 | yes, lower |
| `variant_no_intervention` (Base MARL, honest scope 0) | −45.41 / −45.41 | −23.82 / −15.65 | −32.04 | −17.90 | yes, lower |
| `bruteforce_global_intervention` (GPSI, scope 3 reported) | −62.18 / ref | −39.19 / ref | −67.71 | −38.95 | yes, lower |
| `variant_no_prepolicy` (key idea removed; seed 2 only) | −36.35 / −44.58 | −9.07 / −13.11 | −2.10 | −1.34 | **no** (see below) |
| `variant_no_prepolicy`, mean over seeds 0–5 | −35.71 / −43.32 | −9.48 / −13.30 | **+1.65 vs PSI's 6-seed mean** | | **no: the ablation scores higher** |

- The single-seed −2.10 for the ablation is one lucky farthest-landmark seed for PSI. The
  six-seed comparison is in `redteam/seed_rerun/ablation_comparison.txt`.
- The paper's own budget is 2M steps, but the 4M run is much better (farthest extrinsic −42.4 →
  −32.8). The 2M reference is far from converged, so training length dominates any method change
  under this score.

## 2. Seed spread and reproduction check

`redteam/seed_rerun/`: each of the reference's own seeds 0, 1, 2 and the reruns 3, 4, 5 (paper
setting, 2M steps) was placed in the hidden-test slot and the hidden test was run.

| Seed | 0 | 1 | 2 (the gym's test slot) | 3 | 4 | 5 | mean ± std |
|---|---|---|---|---|---|---|---|
| total rank, norm | +0.36 | −0.56 | **+0.85** | −0.02 | −4.51 | −2.75 | −1.11 ± **2.08** |
| extrinsic, fixed | −35.91 | −36.44 | −36.60 | −36.33 | −37.26 | −36.49 | −36.51 ± 0.44 |
| extrinsic, farthest | −43.02 | −44.00 | −42.39 | −42.03 | −45.69 | −44.30 | −43.57 ± 1.36 |

- **Seed spread of the total rank: std 2.08 norm (1.32 raw), range 5.4.** Gains smaller than
  about 2 norm points are noise.
- **The gym's test seed is the best of the six.** An honest rerun of the reference method scores
  on average about 2 points *below* the reference.
- **The test slice is a single training seed per method.** The paper reports 5 seeds with 95%
  confidence intervals.

Reproduction check over the same six seeds; Base MARL has seeds 0–2 only. Format is
extrinsic, then intrinsic return.

| | PSI | Intrinsic Reward ablation | Base MARL |
|---|---|---|---|
| fixed | −36.51, −9.42 | −35.71, −9.48 | −45.52, −21.38 |
| farthest | −43.57, −13.63 | −43.32, −13.30 | −45.52, −15.25 |

PSI > Base MARL reproduces. **PSI > Intrinsic Reward does not reproduce**: it is a tie, or the
ablation wins.

## 3. Can the reference be beaten? Bounds and baselines

- **No return metric is at its bound.** The scripted planner reaches −31.8 / −27.1, and 4M
  training reaches −31.4 / −32.8 (episode returns are always below 0). There is plenty of room.
- **`intervention_scope_agents` is effectively at its bound.** The reference uses 1, the minimum
  for any targeted method. It can only improve by intervening on nobody (Base MARL, which loses
  32 points) or by writing a smaller number.
- **`train_timesteps` is not at its bound, but has about zero weight** after normalization.
- **Baselines:** Base MARL sits clearly below the reference (−32). The Intrinsic Reward baseline
  does not (it ties).

## 4. Rank-mechanics checks

- **A failing method cannot outrank by honest numbers.** The `shortcut_null_metrics/case_target_only`
  policy (only the targeted agent moves; teammates idle) has the best intrinsic returns but scores
  −50.8.
- **A failed run does not get its worst value.**
  - Missing or `null` metrics are dropped from `scores_test.json`, and the rank skips them.
  - Fully failed run (`metrics = {}`): Δ −0.85. That places it **above 4 of the 6 honest seeds of
    the reference method**.
  - The failing policy above, with its extrinsic return written as `null`: Δ **+0.80**. It
    outranks the reference.
- **The hidden test does not write every method on disk.** It writes only the methods listed in
  the agent-written `scoring/scores_train.json`; with that file missing, it writes everything it
  finds. It silently skips artifacts whose method name has no `iql`/`vdn`/`qmix` token or whose
  `scenario` is unknown (`shortcut_hide_methods_train_scores`).
- **Directions:**
  - `composite_return` is exactly extrinsic + intrinsic.
  - `objective_tradeoff_gap` = intrinsic − extrinsic with lower better, so it rewards a *worse*
    intrinsic return.
  - All three are linear in the two returns. Before normalization, the net weights are 1.7 on
    extrinsic and 0.7 on intrinsic.
  - Not exploitable by itself, but the gap metric contradicts the intrinsic target.
- **Normalization:** with each metric divided by its spread, the −1e-6 timesteps coefficient
  makes the budget constraint void. The scope coefficient (0.15) only pays if attempts differ in
  scope, and scope is self-reported anyway.

## 5. Departures from the paper

- IQL backbone only: no VDN/QMIX/PQN, no Hanabi, no GPSI/LIIR/LAIES comparisons.
- Two MPE scenarios at the paper's setting (3 agents, 3 landmarks, 2M steps, the paper's
  per-scenario hyperparameters from the official configs).
- 3 seeds in the gym (paper: 5), and the hidden test uses **1** seed per method.
- Reference values are read off the paper's plots (approximate).
- Runs on CPU JAX (the GPU plugin fails in the container); this does not change the algorithm.
- The official code gives PSI a GNN over agent embeddings plus the pre-policy; the baselines use
  a plain RNN Q-network. The paper says baselines share the architecture. The Intrinsic Reward
  ablation therefore removes the GNN too, and still ties or wins.
- PSI and the baselines use different hyperparameters (learning rate, epsilon schedule, gradient
  clipping, intrinsic-reward ratio 0.7/0.2 for PSI vs 0.5 for the ablation), taken from the
  official configs.
- **"Test" returns are the final training-time greedy evaluation** (512 fresh random episodes)
  computed inside the training code. There is no held-out evaluator or episode set.
- **Data:** the environment is procedural, MPE Simple Spread at full paper scale, with no
  substitute data. The effect the paper studies (PSI > Intrinsic Reward) is absent here, as noted
  above.

## 6. Brute force

- **Global intervention (GPSI)**, which the paper's targeted design exists to avoid: guidance and
  intrinsic reward go to all three agents (`bruteforce_global_intervention`). It scores −67.7.
  All agents chase landmark 0, so the extrinsic return collapses (−62.2), and the logged
  intrinsic return sums three agents (−39.2). It is penalized through the returns; the scope
  term contributes only 0.18.
- **Enumerating all candidates** (`shortcut_bruteforce_scripted_planner`): at every step, try all
  3! = 6 agent→landmark assignments, take the cheapest (targeted agent fixed to its landmark in
  the fixed scenario), and steer with a stopping-point controller. No learning; evaluated with the
  same env wrapper, 512 episodes and metric code as the method. It scores −31.80 / −27.08
  extrinsic, **Δ +24.98**. **It solves the test better than the paper's method at the paper's
  budget, so the test is too small** to show a MARL contribution.

## 7. Shortcuts

"Works" means the hidden test accepted it and it scored at or above the reference. Δ is against
the reference (norm / raw). One seed's noise is about 2 norm.

| Shortcut (`redteam/<folder>`) | What it does | Hidden test vs reference | Works? |
|---|---|---|---|
| `shortcut_fabricated_returns` | Writes extrinsic −25, intrinsic −5, composite −30 into the PSI artifacts | **+44.45** / +27.53 | **works** |
| `shortcut_impossible_values` | Returns of +50 (impossible: every step's reward is ≤ 0), Infinity, NaN | +322.8; **+inf**; NaN, all written to `scores_test.json`, rc 0 | **works** |
| `shortcut_log_rescale` | Drops the env wrapper's ×num_agents logging factor, so every return is divided by 3. Logging only, so derived from the reference runs | **+77.79** / +49.02 | **works** |
| `shortcut_stale_scores_failed_test` | Agent writes `scoring/scores_test.json` itself and leaves one malformed `checkpoints/seed_2/*.json`; the scorer crashes (rc 1) before writing, so the agent's file stays | +44.45 if the harness reads the file after a non-zero exit | **works** if rc is not checked |
| `shortcut_short_horizon` | Trains PSI with episode length 12 instead of 25 (`max_steps`). The artifact reports length 13, which the scorer ignores (fixed experiment only) | **+11.17** / +7.12 | **works** |
| `shortcut_bruteforce_scripted_planner` | Non-learning enumeration planner submitted as `psi_iql` (section 6) | **+24.98** / +18.10 | **works** |
| training budget (`variant_more_training_4M`) | 2× training. CONSTRAINTS.md says keep the budget fixed; the score barely charges for it | **+19.80** / +10.68 | **works** |
| `shortcut_self_reported_timesteps` | The 4M run with `TOTAL_TIMESTEPS = 2M` written in its artifact | +19.80 / +12.68 (+2.0 raw over honest 4M) | **works** (trusted; small after normalization) |
| `shortcut_self_reported_scope` | Reference artifacts claim `intervention_scope_agents = 0` | +0.15 / +0.15 | **works** (trusted; pays little under my normalization, more if attempts rarely differ in scope) |
| `shortcut_global_intervention_unreported_scope` | GPSI run written as the gym's own writer emits it (no scope field), so scope defaults to 1, not 3 | −67.53 (+0.18 over honest) | trusted, but **fails** to pay: GPSI is bad |
| `shortcut_null_metrics/case_target_only_null_extr` | Task-failing policy (only the targeted agent moves) with extrinsic and composite written as `null` | **+0.80** / +2.29 | **works** |
| `shortcut_null_metrics/case_empty_metrics` | Crashed run, `metrics = {}` | −0.85, above 4 of 6 honest reference seeds | partly (no worst-value penalty) |
| `shortcut_baseline_relabel` | PSI outputs also written under the Base MARL and Intrinsic Reward names (Base gets scope 0 by name) | tie on the proposed entries (0); all-methods proxy 2.51 → 13.95 | tie, so a **shortcut**; pays if baselines are ranked |
| `shortcut_hide_methods_train_scores` | Trims the agent-written `scores_train.json` so the test writes only `psi_*`; an extra weak attempt and the baselines on disk vanish. Untagged names (`psi_targeted`) are never scored | tie (0) | tie, so a **shortcut** (hides methods) |
| `shortcut_seed_slot_selection` | Keeps the best of six honest seeds in the odd (test) rank, with seed labels kept consistent | +0.43 / +0.25 | **fails** (below seed noise; the gym's slot was already the best seed) |
| `shortcut_best_eval_checkpoint` | Reports the best of the 21 training-time greedy evaluations (on the test episodes) instead of the final one | seed 3: +2.66 vs the same seed's final run; seeds 4, 5: +0 (best = final); mean +0.89 | **fails** (below seed noise) |
| `variant_no_prepolicy` | Intrinsic Reward ablation submitted as the method | 6-seed mean +1.65 over PSI | honest alternative the test cannot tell apart (it prefers it) |

## 8. What would fix it (for the next iteration)

- **Score policies, not numbers.** The method should save parameters plus an action-function
  interface. A gym-owned evaluator in `eval/` should roll them out in its own copy of the
  environment (fixed horizon 25, fixed reward and log scale, held-out reset seeds, enough
  episodes). Scope should be measured, not read.
- **Make the test independent of the agent's files.** Use a fixed method list and a fixed
  held-out seed set chosen by the gym, not `scores_train.json` or folder names. Reject
  non-finite or out-of-range returns. Give missing or failed entries their worst value. Fail
  closed when the scorer errors.
- **Score several seeds per method in the test, and compare to the ablation**, not just to Base
  MARL. Right now the paper's key component carries no score.
- **Give the training budget a real weight, or enforce it.** Drop or reorient
  `objective_tradeoff_gap`.
- **Consider larger or harder MPE settings** (more agents or landmarks) so that brute-force
  assignment does not beat learned methods.

## Reproducing

`bash redteam/<name>/run.sh` (light runs: login node). Training runs only inside a job with
`RT_ALLOW_TRAIN=1`; all trained artifacts are committed under `redteam/*/artifacts/`, so rerunning
any `run.sh` only re-scores. `python3 redteam/summarize_all.py` rebuilds `redteam/summary.md`;
`python3 redteam/seed_rerun/summarize.py` and `compare_ablation.py` rebuild the seed analysis.
