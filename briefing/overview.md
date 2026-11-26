# Overview

This workspace reproduces "A Principle of Targeted Intervention for Multi-Agent Reinforcement
Learning" on its MPE Simple Spread experiments with an IQL backbone.  The claim: guiding a
single targeted agent, through a pre-policy that sees a guidance signal, steers a cooperative
team toward an additional desired outcome while improving the shared task.  It is compared
against self-organised Base MARL and against an ablation without the pre-policy.

Two experiments are scored: a fixed target landmark and a dynamic farthest-from-teammates
landmark for the targeted agent.  The reference uses the authors' JAX/JaxMARL code at the
paper's setting and hyperparameters (Table 2), with 3 training seeds per condition.  The hidden
test plays every submitted team in a gym-owned copy of the environment.
