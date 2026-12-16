# 原始实验范围统一任务包

- 日期与阶段：2026-11-30，S3 实验实施与 S5 一致性复核。
- 授权：用户明确要求只保留原文完整模型、三项消融与 PPO/FCFS/Wang 等三个系统基线，优化相关文件，不增加实验。
- 正本：chapters/03_methods_experiments_brief.md 的 3.4；保持两份章节 3.4 原文。
- 实验标识：m1（有固定近期偏置的完整 SAC）、s0（无风险 SAC）、b0（时间风险器，无空间注意力）、a_b（只将完整模型近期偏置归零）、ppo（无风险连续动作 PPO）、fcfs、mixed（Wang 等 Go/Stop 方法）。
- 当前协议：original-v1；历史 main-v3/p5-v2 的原始运行、哈希、权重与审计不改写。当前入口拒绝额外组，不把历史 M1 权重用于新定义。
- 共同设置：现有 physical-progress-v3 基础奖励、H=10 标签、相同训练预算及学习组共同场景；风险组共同自然比例加权和更新门控；这些是统一训练设置，不作为新增实验。
- 训练/测试重复：训练种子 11/23/37，固定 nominal 测试流与测试种子 3000/3001/3002、3600 仿真步；不设置独立密度/敏感性/离线校准/特征处理消融实验。
- 允许编辑：当前 src/scripts/tests、README、技术规范、当前 plan 索引/协议/追踪与章节 3.1–3.3。references 与已有运行和历史审计只读。
- 子任务边界：策略子任务独占 src/sac_rwb/algos/system_baselines.py、tests/test_system_baselines.py、plan/review/system-baseline-sources.md；文档子任务独占 README.md、research_implementation_plan.md、plan/p5/README.md、plan/experiment-protocol.md、plan/project-overview.md、plan/outline.md、plan/evidence-map.md、plan/stage-gates.md、plan/README.md、plan/review/method-experiment-traceability.md 和两份章节；主控负责其余代码、协议、回归和 progress。
- 拒收：额外实验混入当前协议；w/o biased attention 同时改变其他模块；将无训练策略冒充 Wang 复现；用旧结果冒充新结果；损坏未提交奖励日志改动。
- 验证：原文 3.4 哈希、references 哈希、当前实验集合/结构/输入掩码/真实参数更新/冻结评价/预算和退出路径的回归，完整本地单元测试与配置预检。CPU 合成检查不作为 SUMO/CUDA 性能证据。
- 交付：一致的当前方案、运行入口、文档、验证记录；如目标环境无法运行，明确披露，不伪造结果。
