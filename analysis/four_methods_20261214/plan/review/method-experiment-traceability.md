# Method/experiment traceability and independent source review

Independent reviewer: source_review agent (read-only); scope packet plan/task-packet.md. No references files were accessed. Source review completed before the report.

| Claim family | Implementation evidence | Experiment evidence | Allowed claim / boundary |
|---|---|---|---|
| Shared physical metrics | p5_metrics.py:15-112; Env.py:204-221,479-481,673-698 | Every training physical trajectory and all test physical trajectories recomputed | AQL is control-zone occupancy; AWT is group-time mean; CR is reference count/entry ratio, not accident probability |
| M1 continuous risk-shaped learning | SAC.py; original_models.py; joint_risk.py; p5_worker.py:134-148 | 3 full trained models, reward decompositions and actual update telemetry | Describe observed learning trends; cannot attribute causal benefit to Transformer without ablation |
| Risk prediction | joint_risk.py:18-86, risk_optimization.py | Existing delayed prequential last-10000 diagnostics | Report Brier/log-loss and score recall/FPR with separate thresholds; preserve seed23 worse-than-prior Brier; no held-out generalization claim |
| PPO baseline | system_baselines.py:31-287; frozen protocol.ppo | All 3 trained models, common test routes/horizon | Compare whole implemented method, not universal optimizer superiority |
| FCFS | system_baselines.py:482-519 | 3 fixed-horizon simulations | No training; reservation mechanism consistent with conservative trade-off, no zero-collision guarantee |
| Wang adaptation | mixed_author/learner.py:14-29,90-107; observation.py:24-61; controller.py:20-41; env_adapter.py:46-80 | All committed epoch summaries/directories and 3 common-actuator tests | Rainbow DQN adaptation, 96D/100m perception, Stop/Go + conflict protection, common ±3 acceleration. Not unmodified paper experiment |
| Reward comparability | Env.py:898-918; mixed_author/adapter.py:153-166 | Real per-epoch rewards | Total reward facets; Wang physical_reward includes collision and cannot be renamed efficiency; unrecorded component remains missing |
| Training budget | mixed_author/adapter.py:144-151 and frozen plans | 200000 decisions per learning run; actual simulation_steps/counts retained | Equal decision budget, unequal simulation exposure, agent transitions and update counts; count facets plus normalized rate; no equal-compute convergence claim |
| Frozen inference | p5_worker.py:321-349; mixed_author/adapter.py evaluation | Final model hash and zero learning updates | M1 actor only without risk inference; Wang conflict protection retained. Compare system safety-efficiency trade-off |

Independent reviewer explicitly identified the missing Wang efficiency component, different physical horizons, CR semantics and adverse seed23 risk diagnostic. All are carried into the analysis. No unsupported mechanism claim is accepted.
