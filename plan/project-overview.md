# 项目与当前实验范围

本项目属于交通控制与强化学习的工程研究。方法章节为[第三章](../chapters/03_methods_experiments.md)，[精简稿](../chapters/03_methods_experiments_brief.md)提供对应简述；本轮保持两份 3.4 原文，只使方法、代码与执行协议重新一致。

当前协议 `original-v1` 只采用 M1 完整模型、S0 无风险 SAC、B0 无空间注意力、A-B 无近期偏置，以及无风险 PPO、FCFS、Wang 等混合交通方法。M1 恢复固定近期偏置 beta=0.2，A-B 仅置零偏置。共同训练设置见[实现规范](../research_implementation_plan.md)，默认新修订risk-balanced-20261203参数见[p5/protocol_optimized.json](p5/protocol_optimized.json)，旧参数文件保留。

章节结构保留 3.1 研究问题、3.2 方法流程、3.3 数学机制与训练、3.4 实验设计；不增加章节或实验。目标是核查安全与效率表现，不预设 M1 优胜。旧P5结果已按用户要求清理；本次三种子300Episode运行尚无性能结果，mixed属于保留设计且不在本次范围。历史 main-v3 seed 41 训练已完成，但使用不同模型定义，不计入当前研究证据。

`references/`、历史运行和审计只读；当前调整任务包见[范围统一任务](task-packets/original-experiment-scope.md)。

当前优化任务与验证见[任务包](task-packets/m1-optimization-20261203.md)及[P5运行说明](p5/README.md)。新修订保留时空核心、beta=.2与公平公共设置，修改风险样本保留、平衡BCE、风险映射和随机流隔离，不以单种子结果宣称优势。

2026-12-03当前执行范围覆盖此前运行设置：仅M1/S0，同种子11/23/37；每种子300 Episode×1000决策步，对应种子测试1500仿真步，自动6训练+6测试。参数正本p5/m1_s0_paired.json，入口scripts/run_m1_s0_paired.py。旧P5产物及独立分析文档已清理，本次未启动训练/测试。服务器命令见p5/README.md。
