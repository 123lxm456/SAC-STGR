# 当前章节与实验大纲

论文第三章保持既有结构，不新增实验或章节。

| 位置 | 内容与边界 |
|---|---|
| 3.1 | 无信号交叉口决策问题；八组聚合观测的表示边界 |
| 3.2 | 98 维输入、动作条件九 token 空间编码、逐位置时间编码与自车读出 |
| 3.3 | 固定近期偏置 beta=0.2、H=10 标签、共同风险训练和物理基础奖励 |
| 3.4 | 原文完整模型＋三消融＋三个系统基线，五项物理指标及多次独立实验 |

完整模型为 M1；消融为 w/o risk predictor、w/o spatial interaction、w/o biased attention；系统基线为无风险 PPO、FCFS、Wang 等（2025）混合交通方法。w/o biased attention 只归零偏置；w/o spatial interaction 移除空间编码及注意力读出、保留同宽时间风险器并用无参数均值上下文。实验不包含额外候选、超参数敏感性、密度变化或离线校准。

方法解释见[实现规范](../research_implementation_plan.md)，证据对应见[方法实验追踪](review/method-experiment-traceability.md)。当前协议无结果；mixed 还需作者 Rainbow DQN 的实际适配，不以自拟规则填补。
