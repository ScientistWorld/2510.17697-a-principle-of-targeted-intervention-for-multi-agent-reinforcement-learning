# Problem Definition

Cooperative multi-agent reinforcement learning with an additional desired outcome for one
designated agent.

The environment is MPE Simple Spread with three agents and three landmarks in the plane
(discrete actions: no-op, ±x, ±y; 26 steps per episode; random initial positions in
[-1, 1]²).  The team shares the task reward: every landmark should be covered by some agent,
and agents should not collide.  Agent 0 is the *targeted agent*: in addition to the shared task
it has a desired outcome that the other agents are not told about:

- **fixed landmark**: agent 0 should be close to landmark 0;
- **farthest landmark**: agent 0 should be close to the landmark whose nearest teammate
  (agent 1 or 2) is farthest away, recomputed every step.

External guidance may reach agent 0 only.  Its observation carries one guidance feature, its
previous-step targeted reward (minus its distance to the target landmark); the other agents'
observations carry 0 there.  The non-targeted agents must coordinate with agent 0 through the
shared task alone.

The goal is a training method that produces a team which does well on the shared task and on
agent 0's desired outcome at the same time.  Each team is trained from environment interaction
with a fixed budget of 2,000,000 environment steps per training seed, for training seeds 0, 1
and 2.  The training code and environment used by the reference live in `method/`.  Any
training procedure is allowed within the constraints in `scoring/CONSTRAINTS.md`.

Observation of agent i (19 features): own velocity (2), own position (2), the three landmark
positions relative to i (6), the other two agents' positions relative to i in ascending agent
order (4), four communication channels that are always 0, and the guidance feature (1).
