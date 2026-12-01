# M1 与 S0 训练结果分析包

本目录集中保存 M1 seed 11 与 S0 seed 11 的训练曲线、量化对比、提取数据和复现材料。所有结果均来自 `plan/p5/runs` 下已经完成的真实训练，不包含重新训练、模拟数据或配置修改。

## 核心结论

- 两次训练均完成 100,000 决策步和 100 个 episode。
- M1 的 Reward 收敛代理在 15,000 步达到，S0 在 27,000 步达到；该比较基于各自终值，不能解释为 M1 最终 Reward 更高。
- 最后 20 个 episode 中，M1 的碰撞率为 2.7529，S0 为 3.1741，M1 低 13.27%。
- 同期 M1 的 Reward 更低，AQL 高 3.82%，AWT 高 284.76%，平均速度低 0.078%，到达车辆少 0.386%。
- M1 在第 81 个 episode 出现真实交通效率异常，其尾段 Reward、AQL、AWT 和速度波动均明显大于 S0。
- 当前每种方法仅有一个 seed，且指标来自训练 episode，不能据此声称统计显著性或独立测试泛化优势。

详细解释见 [analysis.md](analysis.md)。

## 文件说明

| 文件 | 内容 |
|---|---|
| `analysis.md` | 完整中文对比分析与结论边界 |
| `fig1_training_metrics.png/.svg` | 碰撞率、Reward、AQL、AWT、速度和到达数训练曲线 |
| `fig2_training_losses.png/.svg` | Q、Actor、温度参数及风险模型 Loss 曲线 |
| `m1_s0_episode_metrics.csv` | 200 条真实 episode 级指标 |
| `m1_s0_training_losses.csv` | 19,602 条真实优化日志 |
| `m1_s0_summary.csv` | 全程与尾段描述统计 |
| `m1_s0_comparison.csv` | M1/S0 绝对及方向化相对差异 |
| `m1_s0_convergence.csv` | Reward 收敛代理计算结果 |
| `source_manifest.json` | 原始文件聚合哈希、记录数与处理规则 |
| `plot_m1_s0_training.py` | 数据提取、统计和绘图脚本 |
| `verify_outputs.py` | 本目录数据与原始日志逐值一致性验证脚本 |
| `verification.txt` | 最近一次验证结果 |

## 图表

![训练安全与效率曲线](fig1_training_metrics.png)

![优化损失曲线](fig2_training_losses.png)

## 数据口径

碰撞率为物理车辆对碰撞起始事件/1,000 辆出发车辆。AQL 与 AWT 是 episode 内组—时间均值。淡色曲线为真实记录值，实线仅用于展示趋势；所有量化结论均由未平滑数据计算。S0 不含风险模型，其风险 Loss 保持缺失而非补零。

