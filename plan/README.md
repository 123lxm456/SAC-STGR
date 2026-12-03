# 实验文件索引

当前执行参数正本为 `p5/m1_s0_paired.json`（仅M1/S0三种子，risk-balanced-20261203修订），范围固定为完整模型、三个消融和三个系统基线。定义与运行见[p5/README.md](p5/README.md)及[实现规范](../research_implementation_plan.md)。

| 路径 | 用途与边界 |
|---|---|
| `p5/protocol_optimized.json`、`p5/m1_s0_optimized.json` | 当前研究及单种子参数；旧protocol.json/m1_s0_single.json保留 |
| `p5/runs/` | 不可覆盖的新旧运行；每次根据保存的 protocol/version、源码与权重哈希判断归属 |
| `project-overview.md`、`outline.md`、`experiment-protocol.md` | 当前范围、章节结构和公平比较设置 |
| `review/method-experiment-traceability.md` | 当前原定实验与方法关系、允许结论和缺口 |
| `task-packets/original-experiment-scope.md` | 本轮收敛范围及文件所有权 |
| `p0`～`p4`、`acceptance/` | 历史阶段证据及验收；不证明 current original-v1 性能 |
| `review/` 中其他旧凭据、历史任务包 | 按记录时的源码、协议和日期解释，不作为额外现行实验 |

现存 main-v3 seed 41 M1 训练已完成，但其无近期偏置及额外优化与恢复后的 M1 不同。旧 plan、模型、日志、冻结哈希和审计不改写，不补写推测奖励。当前 mixed 尚需真实作者 Rainbow DQN 适配，不用自拟规则填补。

逐决策奖励、分段物理指标与 TensorBoard 保留；gzip 无损压缩和 memmap 回放属于共同存储实现。TensorBoard 事件可由已有 JSON 重建，模型和原始物理轨迹须保留。`references/` 始终严格只读。

本轮指标核查、真实根因、代码优化与验证见[运行说明](p5/README.md)，旧P5结果与results/m1_s0_analysis已清理，本次尚无性能结论。

本次使用run_m1_s0_paired.py：300×1000训练/1500步对应测试；旧P5运行与结果分析已删除，P0–P4、references、源码与配置保留。
