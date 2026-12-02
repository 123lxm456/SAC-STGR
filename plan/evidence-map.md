# 当前方法与证据索引

| 依据 | 用途 | 证据边界 |
|---|---|---|
| [精简稿 3.4](../chapters/03_methods_experiments_brief.md#34-实验设计) | 锁定完整模型、三项消融和三个系统基线 | 当前实验范围正本 |
| [protocol.json](p5/protocol.json) | 记录 original-v1 固定参数及七组集合 | 配置不等于已运行或性能有效 |
| [实现规范](../research_implementation_plan.md) | 模型、监督、奖励、控制与统计口径 | 与当前代码共同核验 |
| [方法实验追踪](review/method-experiment-traceability.md) | 每个原定对照的可支持结论与缺口 | 不添加额外实验 |
| [Wang 等原论文](https://doi.org/10.1177/02783649241284069)及[作者代码](https://github.com/daweidavidwang/MixedTrafficControl) | mixed 的 Rainbow DQN、Go/Stop、观测与冲突裁决依据 | 当前尚待真实作者算法适配，禁止规则冒充 |
| [历史 M1 seed 41 结果](p5/runs/20261129T151735145777Z-m1-41/online/m1/41/result.json) | 已完成 100,000 决策步的旧定义 M1 训练记录 | 无近期偏置且含额外处理，不是恢复后的完整模型 |
| [Dong、Guo 原论文](../references/Dong_Guo_Biased_Attention_Risk_Prediction.pdf) | Table II/III、Figure 5-9 的训练/测试归属、指标标签和消融因素 | Table II AQL 单位与 Table III/源码冲突；部分图注与纵轴冲突 |
| [作者 monitor 源码](../references/SAC-RWB-main/core/monitor.py) | AQL、AWT、CR 的实际累加项、分母和统计时段 | 可证明实现公式，不能证明论文未公开的跨轮次绘图聚合 |
| [作者测试入口](../references/SAC-RWB-main/test_sac.py) | 固定 actor、确定性 1000 步测试、关闭风险预测器、无参数更新 | 仓库缺少论文表格与曲线生成脚本，入口参数还有类型声明错误 |

当前所有性能结论均需 original-v1 配对训练和冻结闭环测试。风险分数不自动代表已校准概率；注意力不代表物理因果重要性。历史记录、references 与旧模型哈希不改写。

旧P5结果和三份相关分析/核查报告已按用户要求删除；当前单种子运行入口与配置见[p5运行说明](p5/README.md)。原始文献、作者源码、必要方法配置和P0–P4证据保留。
