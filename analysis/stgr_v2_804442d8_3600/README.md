# SAC-STGR · v2 实验分析与复现

[分析报告](REPORT.md) · [逐种子终值](data/endpoints.csv) · [训练记录](data/epochs.csv) · [模型配置](data/models.csv) · [调度表](data/schedule.csv) · [输入 SHA-256](data/sha256.txt)

| 实验 | 训练 | flow-0 · 1.00 | flow-1 · 0.75 | flow-2 · 1.25 |
|---|---|---|---|---|
| 对比 | [原图](comparison/training/curves.pdf) · [周期均值](comparison/training/cycles.pdf) | [曲线](comparison/flow-0/curves.pdf) · [三线表](comparison/flow-0/tables.pdf) | [曲线](comparison/flow-1/curves.pdf) · [三线表](comparison/flow-1/tables.pdf) | [曲线](comparison/flow-2/curves.pdf) · [三线表](comparison/flow-2/tables.pdf) |
| 消融 | [原图](ablation/training/curves.pdf) · [周期均值](ablation/training/cycles.pdf) | [曲线](ablation/flow-0/curves.pdf) · [三线表](ablation/flow-0/tables.pdf) | [曲线](ablation/flow-1/curves.pdf) · [三线表](ablation/flow-1/tables.pdf) | [曲线](ablation/flow-2/curves.pdf) · [三线表](ablation/flow-2/tables.pdf) |

所有 PDF 均配同名 600 DPI PNG。statistics.csv 是主图逐点统计，cycle_statistics.csv 是辅助图统计，results.csv 为表格未舍入值。M1 均为蓝色实线。每条主曲线无平滑、无下采样，阴影为均值 ± 一个样本 SD，保留超出物理范围部分。SD 不表示置信区间。

## 数据与协议

唯一实验输入为仓库 experiments/stgr-v2-804442d8，计划文件 [plan.json](../../experiments/stgr-v2-804442d8/plan.json)。读取 18 份训练、3600 个方法种子轮次、63 份独立启动的测试和 226800 个仿真步。两组引用同一份 M1。以下映射按计划、结果和代码核对。

| ID | 图例 | 实际机制 |
|---|---|---|
| m1 | M1 | SAC，空间交互与时间近期偏置，联合风险训练 |
| ppo | PPO | 共享连续策略，latent-kl-v4 |
| fcfs | FCFS | 按路网冲突关系预留通行，无训练 |
| mixed | Wang | Rainbow DQN 作者代码适配，共同环境，flexible 机制开启 |
| s0 | w/o Risk Predictor | 取消预测器与风险塑形 |
| b0 | w/o Spatial Interaction | 替换为适配的 SAC-RWB 时序网络 |
| a_b | w/o Biased Attention | 保留注意力，近期偏置系数置零 |

- 以 scripts/stgr_v2.py 和 scripts/stgr_v2_batch.py 为批次入口，核对计划摘要、协议、路网、场景、权重文件 SHA-256、测试引用摘要、零更新、场景 ID、步号和终值。仅计算权重哈希，不反序列化。99 份计划列出的源码文件在原字节或 CRLF 转 LF 后匹配，见 [source.csv](data/source.csv)。场景文本同样按 LF 核验。输入清单保留文件原始摘要，600 份 Wang 动作文件见 [wang.csv](data/wang.csv)。未调用仿真环境。
- 训练调度由随机数种子 104729 反复打乱九种组合。原始 train 显式车辆的出发时刻按 (原时刻 − offset + 副本序号 / copies) mod 3600 变换，同时按 copies 缩放周期流。offset 为 0、1200、2400，copies 为 1、2、3。所有学习方法逐轮实际 traffic 摘要与计划一致，仿真种子为基础种子 + 1009 × (Epoch − 1)。前 198 轮有 22 个完整周期，最后两轮为零偏移的三倍和两倍需求。每轮 1000 次决策，实际观测 1026–1105 仿真步。200000 次决策后固定最终策略。测试路线来自独立 test 划分，train 和 test 各 19 个路线哈希且无交集。测试每档 3600 步，包含启动和空闲步。显式车辆按路线每四辆抽减或增配一辆，周期流按倍率缩放。
- data/curves.csv 保存逐步原始指标，audit.py 还从每个 physical.jsonl.gz 复算五条曲线并与 test-curves.csv 逐点核对。data/snapshots.csv 每 900 步取一次累计读数。baseline_minus_m1.csv 为同种子基线值减 M1，未经方向调整。

## 统计与指标定义

每种方法、场景和时间点均按种子 11、23、37 等权计算。均值 μ = Σxᵢ/3，样本 SD = √[Σ(xᵢ−μ)²/2]。训练按轮重置，测试第 t 步覆盖 1 到 t 的所有物理步。测试表只取第 3600 步的每种子终值。分母为零的比率缺失，只有三种子齐全才画均值和阴影。训练预测器首轮无更新，保持缺失。

| 指标 | 计算方法 |
|---|---|
| AQL（辆/组）↓ | 各步距受控路口 30 m 内的进口车辆数之和除以组步数，不限制为停驶车辆。测试分母 32 × 3600。 |
| AWT（s）↓ | 各步各组车辆在相应路口的平均等待时间求和，除以组步数。空组为 0，不能解释为已完成行程的平均延误。 |
| CR（%）↓ | 100 × Σreference_conflicts / Σintersection_entries。分子按步计仍可定位于受控路口内部道路的碰撞车辆，分母按路口和物理车辆 ID 对比相邻步占用集合，新出现计一次，内部换道不重复计入。与全网碰撞对事件率有别。 |
| 平均速度（m/s）↑ | 在网车辆速度总和除以车辆步样本数。 |
| 完成车辆数（辆）↑ | 截至当前步到达 ID 并集大小 arrived，含曾碰撞后到达者。补充指标 successful_arrivals 扣除曾碰撞者，completion_fraction 再除以出发 ID 数。 |

令 M、B 为 M1 与基线的跨种子均值。前三项改善率为 100(B−M)/B，后两项为 100(M−B)/B。正数有利于 M1。B 为零记 N/A，并保留方向一致的绝对差 oriented_delta，CR 差为百分点。FCFS 在 flow-1 和 flow-2 的种子 23 为零，仍计入统计，90 个基准均值均非零。每组按未舍入均值判优，精确并列同时加粗。

### 奖励与风险损失

- 根据 Env.py、core/physical_reward.py 和 algos/transition_credit.py，单动作效率项 e = min(1,max(0,行驶增量)/10) − 1，到达步按 10 计。SAC/PPO 的总奖励为 Σ(e − 3r + c)。风险 r 为门控权重乘以先验校正分高于平滑先验的正部，无预测器则不施加该项。碰撞起始时，按车辆对最近 10 个物理步内符合条件的动作分摊 −10，权重为归一化 exp[−0.2 × (碰撞步 − 动作步 − 1)]，替换即时惩罚。分项以 reward-episode 日志为准。Base Reward / Action 为 Σ(e+c) 除以动作记录数。各策略控制的动作数和状态分布不同，奖励和不作统一性能排名。
- Wang 的 author_reward_sum 为学习奖励，physical_reward_sum 为共同环境即时物理奖励，分别单独绘图。根据 mixed_author/env_adapter.py 的逐动作记录，无风险项时物理奖励落在 [−1,0] 或 [−11,−10]，后者加 10 还原 e。每轮检查动作数、取值区间和物理奖励总和。仅效率项可按相同公式与其他方法绘制。
- scripts/p5_worker.py 写入的 risk_loss 为平衡批次 BCE，algos/risk_optimization.py 的实际目标另加权重为 1 的自然样本先验校正 BCE。分别按轮对实际更新记录求均值，见 loss、natural、objective。S0、PPO、Wang 没有该模块。FCFS 无任何训练曲线。
- 辅助图先按种子计算每九轮各指标的算术均值，再跨种子汇总。仅纳入 22 个完整周期，横坐标为周期末 Epoch，首周期损失跳过首轮缺失。data/cycles.csv 保留末尾不足周期的两轮汇总。windows.csv 每窗口含五个完整周期，seed_sd 是三个种子窗口均值的 SD，cycle_sd 是每个种子五个周期均值的 SD 再跨种子平均。末窗与前一窗口重叠，不能作为独立重复。

## 复现

在 analysis 下新建同级空目录，复制本目录五个 Python 脚本后按以下顺序运行，避免替换任何已有输出。Python 3.13.9，pandas 2.3.3，NumPy 2.3.5，Matplotlib 3.10.6，Pillow 11.3.0，需安装 Times New Roman。不要使用禁用断言的 -O。

    python wang.py
    python audit.py
    python diagnostics.py
    python render.py
    python verify.py

verify.py 复核 PNG 分辨率、PDF 字体和矢量内容、各曲线均值和 SD、全部三线表统计与最优标记、90 个相对改善率。代码只在新分析目录写入派生文件。
