# 方法与证据对应

| 解释对象 | 实现 | 实验证据 | 允许结论与限制 |
|---|---|---|---|
| M1风险塑形 | p5_worker.py; joint_risk.py; original_models.py | BCE epoch均值、训练prequential诊断、冻结测试 | 可描述训练风险信号和关联差异；无消融，不能证明独立因果贡献 |
| SAC与PPO优化 | sac/SAC.py; system_baselines.py | 200epoch曲线 | 可描述演化、波动；非相同优化工作量，不能等同墙钟收敛 |
| FCFS预约 | system_baselines.py | 3份完整测试 | 可描述安全效率权衡；无训练收敛曲线 |
| 物理效率与安全 | p5_metrics.py; Env.py | 原始物理日志 | 使用明确口径；参考CR不等同独立事件率，arrived含曾碰撞车辆 |
