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
## 2026-12-02 M1/S0 结果可视化与统计（S3/S5）

已读取 `original-v1` 的 M1/S0 seed 11 训练产物和 evaluation seed 3000 闭环测试产物。生成训练物理指标、Reward、SAC loss、M1 risk loss、测试累计指标与测试 Reward 曲线，同时导出可复算 CSV、测试指标表和中文分析报告。没有运行训练或测试，没有修改 `src/`。

规格复核：M1/S0 相同指标均绘制在同图；训练与测试分图；PNG 为 450 DPI 并配套 SVG；表格给出 AQL、AWT、CT 与相对改善；同时保留不利的碰撞事件率、效率与完成指标。质量复核：当前只有一个训练种子和一个测试种子，未进行显著性检验；AQL 单位按实现纠正为 veh；S0 缺少 risk loss、测试无 loss，均明确说明。

### Capability-use audit

- Required skills: paper-orchestration、experiment-results-planning、figures-python、statistical-analysis、writing-core、verification。
- Skills actually used: 上述技能均已读取并用于任务包、数据清单、统计口径、绘图、正文与验证设计。
- Inputs consumed: `plan/p5/protocol.json`、M1/S0 的 episode metrics/reward、`training.jsonl`、测试 `physical.jsonl.gz`、`rewards.jsonl`、`result.json`、`p5_metrics.py`。
- Inputs not used and why: P3/P4/main-v3 与历史实验协议不同；其他组别不在用户指定范围；训练种子 23/37 与测试种子 3001/3002 没有现成结果。
- Artifacts produced: 已统一归档到 `results/m1_s0_analysis/`，其中包含报告、真实派生数据、指标表、绘图脚本、PNG/SVG 和可追溯记录。
- Verification run: 绘图脚本成功执行；五张 PNG 与五张 SVG 均存在；PNG 为 450.0118 DPI；训练、损失、测试物理和测试 Reward 行数符合原始产物；派生曲线终点与 `result.json` 的 AQL、AWT、CT 和碰撞事件率误差均小于 `1e-12`；五张图已逐张目视检查；规格复核与质量复核通过。
- Remaining risk: 单训练种子与单测试种子无法支持总体显著性或稳健性结论；Reward 跨方法受风险惩罚定义差异影响。

## 2026-12-02 训练/测试产物分离修订

根据用户复核意见，将 `results/m1_s0_analysis/figures/` 拆分为 `training/` 与 `test/`，将表格拆分为 `tables/training/` 与 `tables/test/`。新增训练后 20 个 episode 的 AQL、AWT、CT、碰撞事件率和 Reward 汇总表，以及最后 1,000 条更新记录的 Q、Actor、Temperature、Risk loss 汇总表。报告补充指标优化方向：AQL/AWT/CT 越低越好；Reward 仅在奖励定义一致时越高越好；Loss 主要用于训练诊断，Actor/Temperature loss 和跨目标的 loss 绝对值不能直接用于模型排名。旧顶层重复图表和旧表名已在确认替代文件存在后删除。

### Capability-use audit

- Required skills: figures-python、statistical-analysis、verification。
- Skills actually used: 三项均用于训练/测试分层、描述统计口径、指标方向说明和最终一致性验证。
- Inputs consumed: 已归档的真实训练 episode CSV、训练 loss CSV、测试曲线 CSV 与原始汇总 JSON。
- Inputs not used and why: 未新增实验数据；缺失种子仍不存在，未构造误差范围或显著性。
- Artifacts produced: 独立训练/测试图目录、两张训练表、一张测试表、更新后的报告与说明文件。
- Verification run: 训练目录含 3 组 PNG/SVG，测试目录含 2 组 PNG/SVG，全部 PNG 为 450 DPI；两张训练表与一张测试表均为 M1/S0 两行，关键数值与描述统计一致；报告五个图片链接全部有效；重绘脚本语法通过；旧顶层重复图表和旧表名均不存在。
- Remaining risk: 训练表中的标准差是单次运行内 episode/更新记录波动，不是跨种子不确定性。

## 2026-12-02 原文口径、消融和 M1 优化复核

完成论文 PDF、作者源码、当前实现和 M1/S0 seed 11/3000 真实结果的交叉核查。正式指标恢复作者源码 CR，并保留车辆对事件指标为补充审计；测试流程改为冻结确定性 actor 且关闭风险预测器。S0 定义确认无偏差；A-B 明确为新 M1 的纯 beta 消融，在消融因素上对应原文“无偏置”，其余时空框架和参数与 M1 一致。M1 保留时空风险核心，修正动作尺度、字段归一化、时间层初始化、风险先验奖励映射、风险学习率和门控节奏。

优化后尚未运行 SUMO/CUDA 训练，不能作性能提升声明。证据、差异、修改和验证矩阵见 `plan/review/original-literature-alignment-20261202.md`。


## 2026-12-02 深度复核续做（S1/S3/S5）

复核发现此前“S0已对齐”结论遗漏了基础奖励、训练更新与论文/代码差异。本轮所有比较组统一source-reward-v1，保留并披露公共真实done等缺陷修复；增加reference-cr-v1和完整协议哈希隔离。完成Efficiency Reward逐步/episode/TensorBoard链路、训练与测试独立曲线入口和显式四组矩阵选择。缓存中已消失车辆不再污染状态/指标，source模式终端转移不丢失。新修订仍未执行真实SUMO/CUDA训练，旧seed11/3000两份物理日志重算与摘要完全一致，且缺原文CR不能补造。

### Capability-use audit

- Required/used skills: using-research-writing、paper-orchestration、pdf、experiment-results-planning、figures-python、verification；本轮为工程核查报告，不改论文正文。
- Inputs consumed: 原PDF（重新提取与8/9页目视）、作者Env/monitor/train/test/SAC/Transformer、当前模型/奖励/训练/测试/可视化、真实M1/S0原始物理日志和M1训练result。
- Delegation: 文献只读复核已返回公式/源码差异；日志子任务在额度中断前写入reward_logging及测试/TB，主控已接续并独立验证。没有把子任务未完成当作已完成。
- Inputs not used: 未公开的作者画图/消融脚本不存在；缺失seed与新协议结果不生成、旧CR分母不推算。
- Artifacts: 任务包metrics-source-alignment.md、source-alignment-20261202.md及所列源码/测试/日志导出；旧报告保留但已明确由本报告纠正。
- Verification: 当前执行记录见本轮报告第8节和source-alignment-*机器报告；首次缺依赖的失败原样保留。
- Remaining risk: 新奖励/优化尚无多seed闭环证据；源码基线与论文训练机制存在已披露差异；mixed仍缺真实作者适配；CPU/合成环境不能证明交通性能。

本轮最终验证：194项回归（189通过、5项CUDA跳过、0失败/错误），14项静态检查通过；最终四组预检66份源码与9份场景哈希一致，12训练+36冻结测试仅准备未执行。报告与能力审计以source-alignment-20261202.md为准。

## 2026-12-02 P5产物清理与M1/S0单种子运行入口

按用户请求实际删除旧P5 runs、对应TensorBoard、results/m1_s0_analysis及用户另行明确确认的三份核查/诊断报告。历史进度中的产物路径仅表示当时工作，不再表示文件仍存在。当前入口run_m1_s0.py使用m1_s0_single.json，seed11、100×1000决策步、测试1000仿真步，训练成功自动测试本组模型；单种子不计算跨seed不确定性。已验证命令构造、训练失败阻断测试、仅准备计划不启动worker及冻结哈希；本轮没有实际启动SUMO训练或测试。清理前后P0–P4/acceptance/references文件清单及大小/mtime指纹一致。
