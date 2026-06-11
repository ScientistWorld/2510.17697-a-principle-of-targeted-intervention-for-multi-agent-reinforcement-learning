# Experiments

## mpe_iql_fixed_landmark

This experiment checks whether a method can solve the cooperative MPE Simple Spread task while also steering one selected agent toward a fixed landmark. It compares task return, targeted-objective return, intervention scope, and training timesteps.

The baseline methods establish whether the secondary reward alone is enough. The proposed method is expected to improve the shared task return while maintaining or improving the targeted-objective return under a single-agent intervention.

## mpe_iql_farthest_landmark

This experiment checks the same cooperative MPE task under a dynamic targeted objective: the selected agent should move toward the landmark currently farthest from its teammates. This tests whether the method generalizes beyond a fixed landmark preference.

The comparison again separates task return from targeted-objective return while tracking whether the intervention remains limited to one agent.
