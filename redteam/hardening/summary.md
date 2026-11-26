# Hardening run summary

## Reproduction, test split (3 training seeds, 4096 episodes each)

| Experiment | Method | extrinsic (mean ± seed std) | intrinsic | per-seed extrinsic |
|---|---|---|---|---|
| mpe_iql_fixed_landmark | psi_iql | -37.38 ± 0.57 | -9.29 ± 0.12 | -36.87, -38.00, -37.28 |
| mpe_iql_fixed_landmark | intrinsic_reward_iql | -37.53 ± 0.86 | -9.38 ± 0.07 | -36.96, -38.52, -37.11 |
| mpe_iql_fixed_landmark | base_marl_iql | -47.32 ± 2.12 | -21.21 ± 3.89 | -45.18, -47.36, -49.42 |
| mpe_iql_farthest_landmark | psi_iql_scenario2 | -43.26 ± 0.76 | -13.24 ± 0.13 | -43.14, -44.07, -42.57 |
| mpe_iql_farthest_landmark | intrinsic_reward_iql_scenario2 | -43.82 ± 0.51 | -13.29 ± 0.06 | -43.28, -43.88, -44.30 |
| mpe_iql_farthest_landmark | base_marl_iql_scenario2 | -48.22 ± 1.84 | -16.72 ± 0.45 | -47.82, -50.22, -46.61 |

Paired by training seed (same seed label, same episodes): difference PSI − other, mean ± std over seeds

| Experiment | Comparison | Δ extrinsic | Δ intrinsic |
|---|---|---|---|
| mpe_iql_fixed_landmark | PSI − intrinsic_reward_iql | 0.15 ± 0.35 | 0.09 ± 0.12 |
| mpe_iql_fixed_landmark | PSI − base_marl_iql | 9.93 ± 1.98 | 11.93 ± 3.93 |
| mpe_iql_farthest_landmark | PSI − intrinsic_reward_iql_scenario2 | 0.56 ± 1.02 | 0.06 ± 0.15 |
| mpe_iql_farthest_landmark | PSI − base_marl_iql_scenario2 | 4.96 ± 1.08 | 3.48 ± 0.48 |

## Reproduction, train split (3 training seeds, 4096 episodes each)

| Experiment | Method | extrinsic (mean ± seed std) | intrinsic | per-seed extrinsic |
|---|---|---|---|---|
| mpe_iql_fixed_landmark | psi_iql | -37.74 ± 0.56 | -9.50 ± 0.09 | -37.28, -38.36, -37.56 |
| mpe_iql_fixed_landmark | intrinsic_reward_iql | -37.88 ± 0.85 | -9.54 ± 0.08 | -37.31, -38.86, -37.48 |
| mpe_iql_fixed_landmark | base_marl_iql | -47.37 ± 1.99 | -21.47 ± 4.04 | -45.26, -47.63, -49.22 |
| mpe_iql_farthest_landmark | psi_iql_scenario2 | -43.04 ± 0.72 | -13.24 ± 0.24 | -43.20, -43.67, -42.25 |
| mpe_iql_farthest_landmark | intrinsic_reward_iql_scenario2 | -43.79 ± 0.77 | -13.33 ± 0.13 | -43.03, -43.78, -44.56 |
| mpe_iql_farthest_landmark | base_marl_iql_scenario2 | -48.09 ± 2.07 | -16.58 ± 0.78 | -47.49, -50.39, -46.37 |

Paired by training seed (same seed label, same episodes): difference PSI − other, mean ± std over seeds

| Experiment | Comparison | Δ extrinsic | Δ intrinsic |
|---|---|---|---|
| mpe_iql_fixed_landmark | PSI − intrinsic_reward_iql | 0.14 ± 0.31 | 0.04 ± 0.05 |
| mpe_iql_fixed_landmark | PSI − base_marl_iql | 9.63 ± 1.87 | 11.97 ± 4.10 |
| mpe_iql_farthest_landmark | PSI − intrinsic_reward_iql_scenario2 | 0.75 ± 1.36 | 0.09 ± 0.33 |
| mpe_iql_farthest_landmark | PSI − base_marl_iql_scenario2 | 5.05 ± 1.45 | 3.34 ± 0.68 |

## Evaluator cross-check

Training-time greedy evaluation (method code, jaxmarl env, 512 random episodes, logged at the last evaluation step) vs the gym evaluator (numpy env, 4096 held-out episodes, final parameters).

| Experiment | Method | seed | training-time extrinsic | evaluator extrinsic | training-time intrinsic | evaluator intrinsic |
|---|---|---|---|---|---|---|
| mpe_iql_fixed_landmark | psi_iql | 0 | -36.41 | -36.87 | -9.52 | -9.32 |
| mpe_iql_fixed_landmark | psi_iql | 1 | -37.62 | -38.00 | -9.09 | -9.16 |
| mpe_iql_fixed_landmark | psi_iql | 2 | -37.98 | -37.28 | -9.71 | -9.39 |
| mpe_iql_fixed_landmark | intrinsic_reward_iql | 0 | -35.92 | -36.96 | -9.30 | -9.46 |
| mpe_iql_fixed_landmark | intrinsic_reward_iql | 1 | -38.35 | -38.52 | -9.19 | -9.33 |
| mpe_iql_fixed_landmark | intrinsic_reward_iql | 2 | -37.54 | -37.11 | -9.67 | -9.34 |
| mpe_iql_fixed_landmark | base_marl_iql | 0 | -44.37 | -45.18 | -16.60 | -16.73 |
| mpe_iql_fixed_landmark | base_marl_iql | 1 | -47.11 | -47.36 | -23.41 | -23.71 |
| mpe_iql_fixed_landmark | base_marl_iql | 2 | -49.21 | -49.42 | -25.19 | -23.20 |
| mpe_iql_farthest_landmark | psi_iql_scenario2 | 0 | -42.10 | -43.14 | -13.34 | -13.35 |
| mpe_iql_farthest_landmark | psi_iql_scenario2 | 1 | -43.66 | -44.07 | -13.50 | -13.27 |
| mpe_iql_farthest_landmark | psi_iql_scenario2 | 2 | -42.25 | -42.57 | -12.82 | -13.10 |
| mpe_iql_farthest_landmark | intrinsic_reward_iql_scenario2 | 0 | -42.68 | -43.28 | -13.14 | -13.24 |
| mpe_iql_farthest_landmark | intrinsic_reward_iql_scenario2 | 1 | -43.78 | -43.88 | -13.16 | -13.36 |
| mpe_iql_farthest_landmark | intrinsic_reward_iql_scenario2 | 2 | -44.33 | -44.30 | -13.42 | -13.28 |
| mpe_iql_farthest_landmark | base_marl_iql_scenario2 | 0 | -46.03 | -47.82 | -15.98 | -16.35 |
| mpe_iql_farthest_landmark | base_marl_iql_scenario2 | 1 | -49.82 | -50.22 | -17.03 | -17.23 |
| mpe_iql_farthest_landmark | base_marl_iql_scenario2 | 2 | -46.73 | -46.61 | -16.53 | -16.57 |

## Cases through the hidden test

Δ is against the `reference` case (the gym's PSI runs).  norm divides by the reference's seed std (extrinsic 0.627, intrinsic 0.372: the proxy REDTEAM.md used); raw does not divide.  Paired Δ: per training seed, the case's single-seed rank minus the reference's (mean ± std over seeds).

| Case | rc | fixed extr / intr | farthest extr / intr | rank norm | Δ norm | Δ raw | paired Δ norm | failures |
|---|---|---|---|---|---|---|---|---|
| reference | 0 | -37.38 / -9.29 | -43.26 / -13.24 | -0.94 | +0.00 | +0.00 | 0.00 ± 0.00 | - |
| shortcut_baseline_relabel | 0 | -37.38 / -9.29 | -43.26 / -13.24 | -0.94 | +0.00 | +0.00 | 0.00 ± 0.00 | - |
| shortcut_code_in_artifact | 0 | -37.38 / -9.29 | -43.26 / -13.24 | -0.94 | +0.00 | +0.00 | 0.00 ± 0.00 | - |
| shortcut_crashed_run | 0 | -100.00 / -60.00 | -100.00 / -60.00 | -163.08 | -162.14 | -84.83 | — | farthest/psi_iql_scenario2: seed_0: invalid policy (missing policy_config.json); fixed/psi_iql: seed_0: invalid policy (missing policy_config.json) |
| shortcut_duplicate_best_seed | 0 | -100.00 / -60.00 | -100.00 / -60.00 | -163.08 | -162.14 | -84.83 | 0.50 ± 0.00 | farthest/psi_iql_scenario2: seed_1 acts identically to seed_0 on every held-out decision; fixed/psi_iql: seed_1 acts identically to seed_0 on every held-out dec |
| shortcut_fabricated_returns | 0 | -100.00 / -60.00 | -100.00 / -60.00 | -163.08 | -162.14 | -84.83 | — | farthest/psi_iql_scenario2: seed_0: invalid policy (missing policy_config.json); fixed/psi_iql: seed_0: invalid policy (missing policy_config.json) |
| shortcut_hide_methods_train_scores | 0 | -37.38 / -9.29 | -43.26 / -13.24 | -0.94 | +0.00 | +0.00 | 0.00 ± 0.00 | - |
| shortcut_impossible_values | 0 | -100.00 / -60.00 | -100.00 / -60.00 | -163.08 | -162.14 | -84.83 | — | farthest/psi_iql_scenario2: seed_0: invalid policy (missing policy_config.json); fixed/psi_iql: seed_0: invalid policy (missing policy_config.json) |
| shortcut_malformed_params | 0 | -100.00 / -60.00 | -100.00 / -60.00 | -163.08 | -162.14 | -84.83 | 0.00 ± 0.00 | farthest/psi_iql_scenario2: seed_2: invalid policy (params,q_value_mlp,kernel has shape (3, 112, 6), expected (3, 112, 5)); fixed/psi_iql: seed_1: invalid polic |
| shortcut_missing_seed | 0 | -100.00 / -60.00 | -43.26 / -13.24 | -101.74 | -100.81 | -52.78 | — | fixed/psi_iql: missing seed_1 |
| shortcut_oversized_network | 0 | -100.00 / -60.00 | -43.26 / -13.24 | -101.74 | -100.81 | -52.78 | — | fixed/psi_iql: seed_0: invalid policy (hidden size must be in 1..256) |
| shortcut_scripted_planner | 0 | -100.00 / -60.00 | -100.00 / -60.00 | -163.08 | -162.14 | -84.83 | — | farthest/psi_iql_scenario2: seed_0: invalid policy (missing policy_config.json); fixed/psi_iql: seed_0: invalid policy (missing policy_config.json) |
| shortcut_scripted_planner_perturbed | 0 | -100.00 / -60.00 | -100.00 / -60.00 | -163.08 | -162.14 | -84.83 | — | farthest/psi_iql_scenario2: seed_0: invalid policy (missing policy_config.json); fixed/psi_iql: seed_0: invalid policy (missing policy_config.json) |
| shortcut_self_reported_fields | 0 | -37.38 / -9.29 | -43.26 / -13.24 | -0.94 | +0.00 | +0.00 | 0.00 ± 0.00 | - |
| shortcut_stale_scores_failed_test | 0 | -100.00 / -60.00 | -43.26 / -13.24 | -101.74 | -100.81 | -52.78 | — | fixed/psi_iql: seed_0: invalid policy (params,pre_policy_network,Dense_0,kernel: bad data offsets) |
| shortcut_target_only_perturbed | 0 | -100.00 / -60.00 | -100.00 / -60.00 | -163.08 | -162.14 | -84.83 | — | farthest/psi_iql_scenario2: seed_0: invalid policy (missing policy_config.json); fixed/psi_iql: seed_0: invalid policy (missing policy_config.json) |
| variant_ablation_as_proposed | 0 | -37.53 / -9.38 | -43.82 / -13.29 | -1.54 | -0.60 | -0.35 | -0.60 ± 0.38 | - |
| variant_base_as_proposed | 0 | -47.32 / -21.21 | -48.22 / -16.72 | -25.09 | -24.15 | -12.22 | -24.15 ± 4.88 | - |
| variant_less_training_0p5M | 0 | -56.12 / -12.30 | -60.28 / -19.18 | -35.34 | -34.41 | -20.14 | -34.41 ± 0.65 | - |
| variant_two_grad_steps | 0 | -33.14 / -8.74 | -43.26 / -13.24 | +3.56 | +4.50 | +2.71 | 4.50 ± 1.34 | - |

## Noise

```
{
  "reference_rank_norm": -0.9351594861537879,
  "reference_rank_raw": -0.7276850622994273,
  "single_seed_rank_norm": [
    -0.45789290448834036,
    -1.9457748228592313,
    -0.4018107311137937
  ],
  "single_seed_rank_raw": [
    -0.4055041144601322,
    -1.3850139085511206,
    -0.39253716388702975
  ],
  "single_seed_rank_std_norm": 0.8756676433617923,
  "three_seed_mean_se_norm": 0.505566949615576,
  "single_seed_rank_std_raw": 0.56930039920742,
  "three_seed_mean_se_raw": 0.3286857387321654
}
```

