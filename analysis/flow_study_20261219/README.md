# 实验分析与复现｜2026-12-19

[阅读实验分析](REPORT.md) · [逐种子测试终值](data/endpoints.csv) · [逐轮训练数据](data/epochs.csv) · [模型与协议](data/models.csv)

| 实验 | 训练 | flow-0（1.00） | flow-1（0.75） | flow-2（1.25） |
|---|---|---|---|---|
| 对比 | [八项指标及 Wang 奖励](comparison/training/curves.pdf) · [共同奖励](comparison/training/common_reward.pdf) | [图](comparison/flow-0/curves.pdf) · [表](comparison/flow-0/tables.pdf) | [图](comparison/flow-1/curves.pdf) · [表](comparison/flow-1/tables.pdf) | [图](comparison/flow-2/curves.pdf) · [表](comparison/flow-2/tables.pdf) |
| 消融 | [八项指标](ablation/training/curves.pdf) · [共同奖励](ablation/training/common_reward.pdf) | [图](ablation/flow-0/curves.pdf) · [表](ablation/flow-0/tables.pdf) | [图](ablation/flow-1/curves.pdf) · [表](ablation/flow-1/tables.pdf) | [图](ablation/flow-2/curves.pdf) · [表](ablation/flow-2/tables.pdf) |

所有 PDF 均有同名 600 DPI PNG。训练和测试各目录下的 statistics.csv 为曲线逐点统计，测试 results.csv 为三线表原值。蓝色实线均为 M1。无平滑，无截尾，阴影为均值 ± 一个样本 SD，可能延伸至物理取值范围之外。曲线横轴依次是 1–200 Epoch 和 1–2,000 Simulation Steps。早期 CR 分母很小，短暂尖峰保留。原始统计中的空值表示未定义或不适用。

## 输入清单与可比性

原始输入均在仓库 experiments 下，固定测试批次 flow-tests-20261218T092305577531205。以该批次 plan.json 的 jobs 为索引，移植原机器绝对路径时只保留 experiments 后的相对路径。没有合并其他旧测、重启失败记录或既有分析产物。

| 代码 | 图例 | 训练批次 | 训练机制 |
|---|---|---|---|
| m1 | M1 | joint-20261208T141950408833973 | SAC + STGR |
| ppo | PPO | 同上 | PPO，无预测器 |
| fcfs | FCFS | 同协议，无模型 | 冲突预留规则，不训练 |
| mixed | Wang | wang-common-200-v1 | Rainbow DQN，作者奖励和冲突机制 |
| s0 | w/o Risk Predictor | ablation-s0-20261216T121037410995Z | 关闭预测器与风险塑形 |
| b0 | w/o Spatial Interaction | ablation-b0-rwb-20261217T015456962014Z | 适配 SAC-RWB 时序网络 |
| a_b | w/o Biased Attention | ablation-a_b-20261217T122904084226Z | 关闭时间近期偏置 |

1. 18 份学习结果，种子均为 11、23、37。每种子 200 × 1,000 次决策，200,000 次后取最终权重。各训练实际观测 1,057–1,101 个仿真步/轮，包含启动、空闲等，故训练完成数不代表固定时长吞吐量。策略更新数、动作空间、奖励和模型规模有差异，决策预算相同不能推出计算预算相同。同种子四种 SAC 的初始 actor 摘要一致。含预测器版本为 H10 标签、平衡采样，每种子记录 19,801 次风险更新。
2. 所有训练计划引用同一 train 路线 SHA-256 前缀 3170b62f，5,203 个需求元素。test-nominal 对应 flow-0，前缀 2f8694d1，11,237 个需求元素。两者各 19 个路线哈希，无交集。场景元数据 100/300 属于划分标记，运行时 SUMO 接收具体的实验种子。训练仅用未缩放 train，不能证明其实际密度与 flow-0 相等。flow-1、2 从 test-nominal 分路线系统抽取或增配显式车辆，同时缩放周期流。计划需求只统计 2,000 步窗口，详见测试 plan.json 的 scheduled 字段。
3. 63 份结果均为独立启动的冻结测试，包含启动和空闲步。检查协议、种子、场景、路网、权重哈希和零更新。同一模型种子在三种流量下复用。训练计划中旧 evaluation 的 1,000 步是原协议设置，本分析采用后续 run_flow_tests.py 独立批次的 2,000 步结果，未拼接。FCFS 的三个种子只体现运行环境变化。跨场景同种子有关联，同一场景各方法配对。训练种子和测试种子一起变化，不能拆分两类方差。
4. 训练用 metrics-episode-*.json、reward-episode-*.json、training.jsonl，Wang 用 training-summary.json 及其引用的 actions.jsonl.gz。测试用各 closed-loop 子目录下的 result.json、test-curves.csv 和 physical.jsonl.gz，另与 test-per-seed.csv 核对。data/sha256.txt 记录提取输入，data/wang_components.csv 记录 600 个动作文件及哈希，data/physical_sha256.txt 记录 63 个测试日志哈希。读取权重仅计算摘要，不反序列化。
5. 源码定位见 scripts 下的 run_flow_tests.py、p5_worker.py、original_worker.py、export_test_curves.py 和 src/sac_rwb 下的 Env.py、core/physical_reward.py、algos/{p4_data,p5_metrics,system_baselines,ablation_models,spatiotemporal_risk_model,joint_risk,risk_optimization}.py、algos/mixed_author/{adapter,env_adapter}.py。当前源码解释日志字段，实际使用配置以各批次记录为准。

## 指标与公式

对每一条运行，在测试第 t 步使用从第 1 步到 t 的全部物理记录。训练每轮重新累计。物理指标覆盖全网或规定进口组，不局限于有动作的车辆。

- AQL（辆/组）= 各步各进口方向组内车辆数之和 / 组步样本数。统计距路口 30 m 内的车辆，不要求停驶。测试 32 组 × 2,000 步。
- AWT（s）= 各步各组在路口的车辆平均等待时间之和 / 组步样本数。空组计 0。它不等于已完成旅程的平均延误。
- CR（%）= 100 × 累计 reference_conflicts / 累计 intersection_entries。分子为各步仍可定位到受控路口内部道路的碰撞车辆集合大小之和，分母为新进入内部车道的分组计数。不同于唯一碰撞车辆占比、全网碰撞对次数。补充量为每千出发车辆的碰撞对事件，连续出现的同一对只记一次。
- 平均速度（m/s）= 各步在网车速总和 / 车辆步样本数。零样本时速度、零进入时 CR 均未定义，保留缺失，仅三种子都有值时画均值与 SD。
- 完成数（辆）= 截至 t 的到达 ID 并集大小 arrived，按项目测试曲线口径，包含曾碰撞后到达者。successful_arrivals 是到达集合扣除曾碰撞集合，completion_fraction = successful_arrivals / departed。表格取第 2,000 步五个终值，避免对累计均值再求时间平均或对累计完成数再求和。
- 效率奖励 e = min(1, max(0, 行驶增量)/10) − 1，v4 到达步令增量为 10。物理总奖励为逐动作求和 Σ(e − 3r − 10I碰撞)。风险信号 r 为门控权重乘以先验校正分超过平滑先验的正部，无风险塑形时为 0。风险项使不同方法的总奖励不宜直接排名。共同奖励为 Σ(e − 10I碰撞)，另给其除以当轮车辆动作记录数的均值。Wang 的学习目标是独立的 author_reward_sum，物理量仅作审计。其无风险项，逐动作物理奖励属于 [−1,0] 或 [−11,−10]，后者加回 10 即得 e。脚本核对动作数及两类奖励总和。
- Risk Model Loss 为当轮实际风险更新的平衡批二元交叉熵算术均值，无更新则留空。第 1 轮没有有效值。窗口分析跳过未定义的损失。PPO、Wang、S0 无此曲线，FCFS 无训练曲线。
- 三个独立种子值 xᵢ 的均值 μ = Σxᵢ/3，样本 SD = √[Σ(xᵢ−μ)²/2]。每个种子等权，时间点和车辆均不充当独立重复。最优值按同场景同实验组的未舍入均值加粗，精确并列一起标出。
- AQL、AWT、CR 越低越好，改善率为 100(B−M)/B。速度、完成数越高越好，改善率为 100(M−B)/B。B、M 为基线与 M1 的跨种子均值。正值有利于 M1。B=0 时记 N/A，保留对应方向的绝对差 oriented_delta（CR 单位为百分点）。个别种子零值仍参与平均。本批次 90 个基线均值均非零。baseline_minus_m1.csv 则统一为逐种子基线减 M1，未调整方向。

## 复现

在本目录运行以下命令。已使用 Python 3.13.9、NumPy 2.3.5、pandas 2.3.3、Matplotlib 3.10.6 和 Pillow，系统需安装 Times New Roman 常规及粗体。不要用 Python 的 -O 选项，检查依赖 assert。输出只写本分析目录，重新执行会更新派生文件。无需 SUMO、GPU 或训练框架。

~~~text
python -B extract.py
python -B wang.py
python -B diagnostics.py
python -B render.py
python -B verify.py
~~~

extract.py 生成 training、models、curves、endpoints 四个 CSV。wang.py 补充 Wang 分量。diagnostics.py 合并为 epochs.csv，另生成 20 轮窗口 windows.csv（窗口号为末轮）、测试切片 snapshots.csv 与逐种子配对差。render.py 从 epochs、curves、endpoints 重建所有图表。verify.py 从原始物理日志独立复算 126,000 步并检查三线表、改善率、PNG 分辨率及 PDF 字体、矢量输出。REPORT.md 是对该固定批次的人工解读，未自动改写。
