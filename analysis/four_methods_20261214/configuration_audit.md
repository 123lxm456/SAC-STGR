# Experimental configuration and realized budgets

Frozen protocol source: joint-20261208T141950408833973/plan.json and wang-common-200-v1/plan.json. Configuration values below are existing settings, not new tuning.

| Method | Observation/action | Learning objective and settings | Frozen inference |
|---|---|---|---|
| M1 | 98D, continuous acceleration ±3 m/s² | SAC: gamma .99, actor/critic lr 3e-4, batch 256, tau .005, adaptive entropy. Warmup 2000 decisions, update every 10, one SAC/risk update per trigger. Risk lr 3e-5 (worker overrides model initializer), minimum 500 risk updates, ramp 1500; H10 real labels, balanced event-group sampling. | Deterministic actor, risk predictor disabled |
| PPO | 98D, continuous acceleration ±3 m/s² | Rollout 1000 decisions, gamma .99, GAE lambda .95, clip .2, up to 10 optimization epochs, minibatch 256, lr 3e-4, target KL .01. Physical reward without M1 risk term. | Deterministic policy |
| FCFS | Physical entry/occupancy and network conflict relations | No optimizer or training; queue by first control-zone entry, reserve granted movements | Fixed rule |
| Wang | 96D/100m perception, Stop/Go request, common ±3 m/s² execution | RLlib 2.5.0 DQN policy; 51 atoms, dueling/double-Q, prioritized replay 50000, alpha .5/beta .4, n_step 1, gamma .99, lr 5e-4, minibatch 32, epsilon 1→.02 over10000 decisions; one replay update per decision after1000. Author reward and flexible conflict mechanism retained. | Greedy requests plus conflict protection |

All learning runs: 200 epochs ×1000 decisions, seeds11/23/37. All tests: 1000 simulation steps at1s, nominal demand, all learning updates zero. Both protocols use matching train/test route identities; this does not make observations/rewards/shields identical.

| Method | Actual epoch simulation-step range | Mean steps/epoch | Vehicle-action samples per epoch (range) | Mean samples/epoch |
|---|---:|---:|---:|---:|
| m1 | 1075–1101 | 1088.2433 | 3609–4180 | 3695.9083 |
| ppo | 1073–1101 | 1089.5350 | 3617–4453 | 3689.8100 |
| wang | 1057–1086 | 1074.5617 | 4498–10785 | 4925.8467 |

Update counters are algorithm-specific; not equal compute. Wang checkpoint runtime is current-attempt time, not necessarily full training cost. See data/training_run_summary.json.

Source evidence: scripts/p5_worker.py:54–95 and train loop; src/sac_rwb/sac/SAC.py:12; src/sac_rwb/algos/mixed_author/learner.py:14–29; frozen PPO protocol. Full Wang effective inherited RLlib config remains in each original online/mixed/<seed>/effective-rllib-config.json.
