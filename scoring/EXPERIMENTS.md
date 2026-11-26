# Experiments

Both experiments use the same cooperative navigation task: three agents must cover three
landmarks without colliding.  One designated agent also has an additional desired outcome that
only it is guided toward.  Each experiment asks whether a training method gets a team to do
both at once.  The team must cover the landmarks, and the designated agent must reach its
desired outcome, under a fixed training budget and with guidance reaching only that agent.
Teams are scored by playing held-out episodes in the gym's own copy of the environment, as
the mean over three independently trained seeds.

## mpe_iql_fixed_landmark (weight 0.6)

The designated agent's desired outcome is a fixed landmark.  This outcome can conflict with
the team's best landmark assignment, so the team has to reorganise around it.

- `extrinsic_return`: how well the team covers the landmarks and avoids collisions (the
  primary metric).
- `intrinsic_return`: how close the designated agent stays to its landmark.

A method that improves the team task by dropping the designated agent's outcome loses on the
second metric.

## mpe_iql_farthest_landmark (weight 0.4)

The desired outcome is dynamic: the landmark currently farthest from the designated agent's
teammates.  This target is more aligned with good coverage, so it tests whether the result
holds when the extra outcome mostly helps the team.  The metrics are the same as above.

## Reference points

- Self-organised training without any guidance (`base_marl_iql*`) scores clearly lower on
  both metrics.
- A guided method without the specific guidance pathway (`intrinsic_reward_iql*`) scores close
  to the reference.
- The reference sits well below the metrics' bounds.  A same-budget training improvement
  scores higher on the hidden test, and so does a hand-coded controller outside the allowed
  submission format.
