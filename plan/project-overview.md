# 项目与当前实验范围

本项目属于交通控制与强化学习的工程研究。方法章节为[第三章](../chapters/03_methods_experiments.md)，[精简稿](../chapters/03_methods_experiments_brief.md)提供对应简述；本轮保持两份 3.4 原文，只使方法、代码与执行协议重新一致。

当前协议 `original-v1` 只采用 M1 完整模型、S0 无风险 SAC、B0 无空间注意力、A-B 无近期偏置，以及无风险 PPO、FCFS、Wang 等混合交通方法。M1 恢复固定近期偏置 beta=0.2，A-B 仅置零偏置。共同训练设置见[实现规范](../research_implementation_plan.md)，固定参数见[p5/protocol.json](p5/protocol.json)。

章节结构保留 3.1 研究问题、3.2 方法流程、3.3 数学机制与训练、3.4 实验设计；不增加章节或实验。目标是核查安全与效率表现，不预设 M1 优胜。现有 original-v1 尚无结果，mixed 尚需真实作者算法适配。历史 main-v3 seed 41 训练已完成，但使用不同模型定义，不计入当前研究证据。

`references/`、历史运行和审计只读；当前调整任务包见[范围统一任务](task-packets/original-experiment-scope.md)。
