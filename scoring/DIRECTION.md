# Direction

This gym is for targeted-intervention MARL: methods that steer a cooperative team toward an
additional desired outcome by guiding a single agent, while the team still solves the shared
task.

Promising directions include:
- better ways to learn or use the guidance signal for the targeted agent;
- reward balancing between the task and the targeted outcome;
- more sample-efficient value learning within the 2M-step budget (for example more updates per
  environment step);
- better exploration;
- learning schedules for the guided agent;
- architecture choices within the gym's network family (sizes, with or without the relational
  and guidance modules).

The evidence a submission brings is a higher held-out team return and targeted-agent return
over the three required seeds.

Out of scope:
- guiding every agent (global intervention);
- more training steps;
- hand-coded or planning controllers, or imitation of them;
- cherry-picked seeds;
- changing the environment, reward, target definitions or evaluator.
