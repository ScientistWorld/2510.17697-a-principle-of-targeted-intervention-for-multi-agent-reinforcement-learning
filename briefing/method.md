# Method

The paper proposes Pre-Strategy Intervention (PSI), a targeted causal intervention for MARL. PSI inserts a pre-decision variable before one selected agent's policy decision. A pre-policy receives the agent observation and a guidance signal derived from the secondary objective, then emits an embedding that is concatenated with the agent's normal learned representation before action-value prediction.

For MPE, the reproduced implementation uses the authors' JAX/JaxMARL IQL code. The PSI agent combines recurrent IQL features, a learned graph embedding over agents/landmarks, and the pre-policy embedding. Training uses the paper's composite reward: environment extrinsic reward plus a weighted intrinsic reward for the targeted agent. The Intrinsic Reward ablation keeps the intrinsic reward but removes the pre-policy/augmented observation pathway; Base MARL removes both.

The official implementation is vendored in `method/psi_official`, with only a small JSON artifact writer added for reproducible scoring.
