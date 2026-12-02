# SAC STGR 时空风险引导交通控制

本次运行采用 [M1/S0单种子配置与命令](plan/p5/README.md)：`scripts/run_m1_s0.py --variant both --seed 11`，每组100×1000训练决策步，训练成功自动进行1000仿真步测试；下文多种子协议保留作独立研究用途。

当前协议为 `original-v1`，实验范围以[精简稿 3.4](chapters/03_methods_experiments_brief.md#34-实验设计)为依据，仅包含完整模型、三个消融和三个系统基线。

| 代码 | 方法 | 与完整模型的关系 |
|---|---|---|
| `m1` | 完整 SAC 时空风险模型 | 动作条件八车流空间注意力、固定近期偏置时间 Transformer、风险奖励 |
| `s0` | 无风险 SAC | 不使用风险预测器或风险奖励 |
| `b0` | 无空间注意力 SAC | 仅使用时间风险器，保留近期偏置及风险奖励 |
| `a_b` | 新方案无近期偏置 SAC | 与 M1 完全相同，仅将固定近期偏置置零 |
| `ppo` | 无风险连续动作 PPO | 与 S0 共用状态、动作边界、基础奖励和动作预算 |
| `fcfs` | 先到先行规则 | 按进入控制区的时间排序，在冲突允许时放行 |
| `mixed` | Wang 等（2025）混合交通方法 | 学习 Go/Stop 决策，并按等待与排队优先级裁决冲突 |

完整模型的近期偏置系数为 0.2。M1 保留时空注意力核心，使用物理动作除以 3、字段投影 LayerNorm 和独立时间层初始化以修正输入尺度与训练稳定性；A-B 继承全部相同设置，仅令 beta=0，对应原文“无偏置”这一消融因素。这些不是新增实验组。当前方案不安排额外的模型、敏感性、密度或离线校准实验。

[实现规范](research_implementation_plan.md)说明模型、共同训练设置与评价口径；[运行说明](plan/p5/README.md)提供命令和结果路径；[protocol.json](plan/p5/protocol.json)是当前参数正本。先准备整套实验，核对计划后再执行：

```bash
conda activate SAC_RWB
cd /home/lxm/codes/SAC-STGR
python -B scripts/run_experiments.py --output-root "$PWD/plan/p5/runs"
```

服务器使用其他路径时替换 `cd`。单组配置预检示例：

```bash
python -B scripts/run_candidate.py --variant m1 --seed 11 --prepare-only --output-root "$PWD/plan/review/preflight"
```

当前 `original-v1` 尚无完整训练与闭环结果。`mixed` 尚需接入真实作者 Rainbow DQN 算法及检查点适配，当前严格接口会报告 `requires_author_adapter`；整套执行在缺少该适配时预检阻断，不会静默漏跑该组。保留的 `main-v3` M1 seed 41 已完成 100,000 决策步，但它使用无近期偏置及额外优化的旧定义，不能充当本协议完整模型或消融结果。P0、P1、P2、P3、P4、历史 P5 验收只适用于各自记录的源码与协议。

逐决策奖励、分段物理指标、真实更新次数、TensorBoard、gzip 无损日志和磁盘映射回放继续保留。源码、输入、计划和权重哈希用于阻止新旧结果混用。已有运行及历史审计不改写，`references/` 严格只读。文件职责见[实验文件索引](plan/README.md)。本地回归使用 `python -B scripts/run_unit_checks.py --output <新的报告路径>`；CPU 检查不能替代目标 SUMO/CUDA 训练或性能验证。


## 2026-12-02 源码对齐修订

当前仍属 original-v1 实验集合，但执行身份增加 `source-aligned-20261202`、`reference-cr-v1` 和完整协议哈希。基础奖励统一改为作者 `source-reward-v1`；旧行程进展奖励、旧权重和缺原文 CR 的日志仅可作历史诊断。训练/测试分别记录 CR (%)、AQL (veh)、AWT (s)，训练另记录 Total/Efficiency Reward 及实际存在的 Risk Model Loss。AQL 为30米区域车辆数，不以停车速度过滤。未进行优化后的真实训练，不能宣称 M1 已优胜。

详细纠正、差异和服务器命令见[当前运行说明](plan/p5/README.md)。正式四组可用 `run_experiments.py --variants m1 s0 b0 a_b --execute`，明确标为子集；缺少 mixed 适配仍会阻断完整七组，不会声称子集已完成全部基线。
