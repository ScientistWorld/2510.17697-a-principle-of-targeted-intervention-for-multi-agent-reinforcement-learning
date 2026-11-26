# Overview

This workspace reproduces the core claim of "A Principle of Targeted Intervention for Multi-Agent Reinforcement Learning": a targeted pre-strategy intervention can improve cooperative task performance while steering one selected agent toward an additional desired outcome.

The first reproduction target is the paper's MPE Simple Spread fixed-landmark experiment with IQL. It compares Base MARL, an Intrinsic Reward ablation, and PSI using the authors' official JAX implementation.

---

# Problem Definition

The task is cooperative multi-agent reinforcement learning with an additional desired outcome for one designated agent. Agents must still solve the shared environment objective, while the targeted agent should also satisfy a secondary behavioral objective.

The minimum benchmark in this workspace uses MPE Simple Spread with three agents and three landmarks. The primary objective is standard cooperative coverage of landmarks while avoiding collisions. The secondary objective assigns the targeted agent a fixed landmark and measures whether it moves toward that landmark during the episode.

A valid submission may use any learning method, but it must output the same artifact format consumed by `scripts/evaluate.sh`: JSON files under `checkpoints/` containing final greedy-evaluation returns. The evaluator does not import from `method/`.

---

# Method

The paper proposes Pre-Strategy Intervention (PSI), a targeted causal intervention for MARL. PSI inserts a pre-decision variable before one selected agent's policy decision. A pre-policy receives the agent observation and a guidance signal derived from the secondary objective, then emits an embedding that is concatenated with the agent's normal learned representation before action-value prediction.

For MPE, the reproduced implementation uses the authors' JAX/JaxMARL IQL code. The PSI agent combines recurrent IQL features, a learned graph embedding over agents/landmarks, and the pre-policy embedding. Training uses the paper's composite reward: environment extrinsic reward plus a weighted intrinsic reward for the targeted agent. The Intrinsic Reward ablation keeps the intrinsic reward but removes the pre-policy/augmented observation pathway; Base MARL removes both.

The official implementation is vendored in `method/psi_official`, with only a small JSON artifact writer added for reproducible scoring.

---

# Evaluation

Evaluation reads JSON artifacts from `checkpoints/` and writes `scoring/scores.json`. Each artifact contains final greedy-evaluation returns for one method and scenario. The evaluator does not import training code and can score any method that writes the same artifact format.

The validated experiments are:

- `mpe_iql_fixed_landmark`: three-agent MPE Simple Spread with a fixed target landmark for the selected agent.
- `mpe_iql_farthest_landmark`: the same environment with a dynamic target equal to the landmark farthest from the selected agent's teammates.

Metrics:

- `extrinsic_return`: greedy policy return for the shared cooperative task. Higher is better, even though returns are usually negative.
- `intrinsic_return`: greedy policy return for the selected agent's secondary objective. Higher is better.
- `composite_return`: sum of the shared-task and secondary-objective evaluation returns. Higher is better.
- `objective_tradeoff_gap`: difference between secondary-objective and shared-task returns. Lower is better because a large gap indicates that one objective is being satisfied while the other remains much worse.
- `intervention_scope_agents`: number of agents receiving explicit secondary-objective guidance. Lower is better as a constraint because the benchmark targets a selected-agent intervention rather than a global intervention.
- `train_timesteps`: environment timesteps processed during training. Lower is better as a resource constraint.

The paper reports most final values in plots rather than tables. `scoring/reference.json` therefore records approximate plotted end values for the reproduced MPE comparisons and labels them as approximate.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 11m | **GPU**: 0.1h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 00:00] - core_claim
- Continuation audit confirmed the existing implementation is the paper's PSI algorithm, not a surrogate: the pre-policy receives augmented observations including the intrinsic objective signal, produces an embedding, masks intervention to the targeted agent, and feeds the embedding into the IQL Q-value network.
- Confirmed `eval/` is independent from `method/` and only reads JSON artifacts under `checkpoints/`.
- Re-ran `python validate.py --compare`; scoring, import separation, artifact-based evaluation, and shared-path checks all passed.

### [2026-06-11 00:00] - core_claim
- Ran the authors' PSI implementation on the MPE Simple Spread fixed-landmark IQL setting at 2,000,000 timesteps.
- Reproduced the central claim on this setting: targeted PSI improves both task return and fixed-landmark intrinsic return over Base MARL, while using a single intervened agent.
- Verified the reusable evaluation pipeline with `python validate.py --compare`; separation and score structure checks pass.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 24m | **GPU**: 0.0h
- **Jobs**: 6 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 6 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 6 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 23m | **GPU**: 0.0h
- **Jobs**: 10 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
