# 当前方法与证据索引

| 依据 | 用途 | 证据边界 |
|---|---|---|
| [精简稿 3.4](../chapters/03_methods_experiments_brief.md#34-实验设计) | 锁定完整模型、三项消融和三个系统基线 | 当前实验范围正本 |
| [protocol.json](p5/protocol.json) | 记录 original-v1 固定参数及七组集合 | 配置不等于已运行或性能有效 |
| [实现规范](../research_implementation_plan.md) | 模型、监督、奖励、控制与统计口径 | 与当前代码共同核验 |
| [方法实验追踪](review/method-experiment-traceability.md) | 每个原定对照的可支持结论与缺口 | 不添加额外实验 |
| [Wang 等原论文](https://doi.org/10.1177/02783649241284069)及[作者代码](https://github.com/daweidavidwang/MixedTrafficControl) | mixed 的 Rainbow DQN、Go/Stop、观测与冲突裁决依据 | 当前尚待真实作者算法适配，禁止规则冒充 |
| [历史 main-v3 分析](review/main-v3-analysis.md) | 解释旧优化与原文不一致的背景 | 历史诊断，不构成 original-v1 结果 |
| [历史 M1 seed 41 结果](p5/runs/20261129T151735145777Z-m1-41/online/m1/41/result.json) | 已完成 100,000 决策步的旧定义 M1 训练记录 | 无近期偏置且含额外处理，不是恢复后的完整模型 |

当前所有性能结论均需 original-v1 配对训练和冻结闭环测试。风险分数不自动代表已校准概率；注意力不代表物理因果重要性。历史记录、references 与旧模型哈希不改写。
