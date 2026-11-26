# Method (reference implementation)

The paper proposes Pre-Strategy Intervention (PSI).  A pre-decision variable is inserted
before the targeted agent's policy.  A pre-policy (a GRU over the agent's observation plus the
guidance signal, i.e. its previous-step intrinsic reward, with a skip connection of that
signal) emits an embedding.  The embedding is concatenated with the agent's own recurrent
features and a graph embedding of its observation before the Q head.  Only the targeted agent
(agent 0) uses its pre-policy embedding.  Training maximises the composite reward: the
extrinsic task reward, plus the intrinsic reward times a ratio for the targeted agent only.

Code: the authors' official JAX/JaxMARL implementation, vendored in `method/psi_official`
(`baselines/QLearning/iql_pre.py`, agent in `agent/iql_agent.py`).  Changes made for the gym:

- **Policy export.** After training, the parameters are saved as a policy artifact
  (`PSI_POLICY_DIR`).
- **`USE_PRE_POLICY` switch.** It builds the paper's two baselines from the same network:
  - **Intrinsic Reward:** the pre-policy is removed and the intrinsic reward is kept.
  - **Base MARL:** the pre-policy and the intrinsic reward are both removed.
- **Paper hyperparameters.** All three conditions use the paper's Table 2 settings per
  scenario, since the paper states the baselines share the method's architecture and training
  setup:
  - **Scenario 1 (fixed landmark):** ε 0.8→0.02, LR 0.0035, intrinsic ratio 0.6, pre-policy
    output 16.
  - **Scenario 2 (farthest landmark):** ε 0.6→0.1, LR 0.0045, ratio 0.2, pre-policy output 32.
  - **Both:** 2M steps, 8 envs × 26 steps, buffer 5000, batch 32, γ 0.9, grad norm 5, target
    update every 200 updates, hidden 64, GNN node size 16.
  - The configs are `config/alg/{psi_iql,intrinsic_reward_iql,base_marl_iql}_s{1,2}.yaml`.

Entry points: `scripts/train_condition.sh <psi|ir|base>_s<1|2> <seed> <out_dir>`, and
`scripts/reproduce.sh` for all 18 reference runs.  CPU JAX: the container's CUDA plugin does
not load, which changes run time, not the algorithm.
