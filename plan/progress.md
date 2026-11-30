# 当前进展

2026-11-30，S3 实验实施与 S5 一致性复核。用户确认只保留完整模型、三个消融和三个系统基线，现行协议统一为 `original-v1`，范围为 m1/b0/a_b/s0/ppo/fcfs/mixed。方案正本仍是[精简稿 3.4](../chapters/03_methods_experiments_brief.md#34-实验设计)，两份 3.4 原文保持不变。

M1 恢复固定近期偏置 0.2；A-B 与 M1 仅偏置不同。B0 移除空间编码及注意力读出，以无参数均值上下文保留纯时间风险器。S0 不采集风险训练样本，不训练或调用风险网络，也不生成风险权重。无风险 PPO 与 FCFS 已接入共同训练/物理评价接口；mixed 必须使用真实作者 Rainbow DQN，当前缺作者训练和检查点适配，状态为 `requires_author_adapter`。整套执行提前阻断，不静默遗漏它，不以替代策略冒充复现。

仅保留共同 nominal 测试需求和多次独立重复；不再安排额外候选模型、特征处理消融、敏感性、密度变化或离线校准实验。共同自然先验训练、门控、物理基础奖励、存储及奖励日志作为统一设置保留。当前入口拒绝额外组，历史 M1 权重不能作为恢复后的完整模型加载。保留的 main-v3 seed 41 已完成训练，但不构成 original-v1 的结果。

运行见[P5 说明](p5/README.md)，方法见[技术规范](../research_implementation_plan.md)，追踪见[方法—实验表](review/method-experiment-traceability.md)。当前没有 original-v1 SUMO/CUDA 实验结果。CPU 合成回归和配置准备不能证明交通性能；完整七组研究结论仍需作者 mixed 适配和目标环境执行。

## 能力使用审计

- 使用技能：using-research-writing、paper-orchestration、experiment-results-planning、verification；文档子任务另使用 writing-core/writing-chapters。按用户指定范围不增加技能建议的其他实验或图表。
- 消费资料：两章原文、当前源码与协议、历史 main-v3 配置和结果摘要、既有奖励日志改动、作者主论文及仓库、PPO 原论文、SUMO 路网格式与冲突索引实现。未编辑 references、历史 Word、旧运行与旧审计。
- 分工：system_baselines 子任务独占系统策略、来源说明及其测试；scope_docs 子任务独占当前说明和章节 3.1–3.3；主控负责版本工厂、范围协议、运行/汇总入口、其余测试和验证。任务边界见[任务包](task-packets/original-experiment-scope.md)。
- 产物：七组协议、原模型及消融、PPO/FCFS、mixed 明确缺失阻断、版本和源码/场景冻结、固定矩阵、五指标重算汇总、当前文档与回归检查。
- 验证：最终完整回归共 181 项，176 通过、5 项 CUDA 跳过，无失败或错误；14 项静态检查通过，含 references 哈希与两章 3.4 哈希。89 份 Python 文件通过 3.7 语法解析。整套配置准备为 18 次学习训练与 57 次冻结评价，覆盖且仅覆盖七种方法；64 份源码及生成场景哈希核验一致。命令、环境及证据见[验证汇总](review/original-scope-verification.json)。未启动目标训练。
- 剩余风险：mixed 尚未完成真实复现；本机无目标 SUMO/CUDA 性能证据；稀有物理事件和风险门控支持量需在正式运行披露。已有工作区改动与历史删除不回滚、不扩大清理。
