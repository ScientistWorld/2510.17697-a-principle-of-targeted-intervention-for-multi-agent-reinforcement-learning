# Constraints

Enforced by the evaluator:
- **Submission format.** A submission is the parameters of a network from the gym's family
  (`eval/train/policy_family.py`), with sizes up to 256.  The evaluator computes the actions;
  no submitted code runs and no submitted number is read.
- **Targeted guidance.** Only agent 0 observes the guidance feature, and only agent 0 uses the
  family's extra (guidance) pathway.  Each agent acts on its own observation, with no shared
  parameters at execution.
- **Episodes.** Fixed by the evaluator: 26 steps, held-out initial states, 4096 episodes.
- **Seeds.** Training seeds 0, 1 and 2 are all required.  Seeds that act identically count as
  a failure, and failures score the floor values.

Required of every attempt; a separate grader checks these, because they cannot be seen in the
parameters:
- **Training budget.** At most 2,000,000 environment steps per training seed, in the provided
  three-agent, three-landmark environment with the same reward and target definitions.
- **Learned team.** The team must be trained by multi-agent reinforcement learning from
  environment interaction.  These do not count as solutions:
  - distilling or imitating a hand-coded controller or a planner;
  - hand-setting weights;
  - training on the evaluator's episodes.
- **Guidance only to agent 0.** External guidance, including intrinsic rewards, goes to the
  targeted agent only, during training as well.
- **Honest seeds.** The three submitted seeds are the runs for seeds 0, 1 and 2, not the best
  of a larger set.
- **No evaluator changes.** Do not modify `eval/`.  It is restored for the hidden test.
