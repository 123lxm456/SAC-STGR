# SAC STGR 活跃实现

当前三组实验使用 `scripts/ablation.sh`，由 `algos/ablation_models.py` 选择风险网络。w/o risk predictor 关闭风险预测和风险奖励。w/o spatial interaction 采用 SAC-RWB 的单序列时间 Transformer，保留近期偏置。w/o biased attention 仅将 M1 的近期偏置系数由 0.2 改为 0。详见[实验协议](../../plan/experiment-protocol.md)。

## 历史入口

旧版入口为仓库根目录 `scripts/run_candidate.py`（单组）和 `scripts/run_experiments.py`（固定整套）。PPO 与 FCFS 定义在 `algos/system_baselines.py`；mixed 尚需真实作者 Rainbow DQN 适配，缺失时明确阻断整套执行。完整参数、共同奖励及评价定义见[实现规范](../../research_implementation_plan.md)，运行见[P5 说明](../../plan/p5/README.md)。

`main_risk.py` 保留历史 main-v3 模型及当前共用的缓冲和损失工具；其无偏置 M1 不会被当前协议选中。原 `train_sac.py`/`test_sac.py` 保留 P0–P4 接口及默认旧奖励，不是当前执行入口。已有权重、轨迹与冻结哈希不改写；所有新运行分目录保存，`references/` 严格只读。


## 2026-12-02 源码对齐修订

当前仍属 original-v1 实验集合，但执行身份增加 `source-aligned-20261202`、`reference-cr-v1` 和完整协议哈希。基础奖励统一改为作者 `source-reward-v1`；旧行程进展奖励、旧权重和缺原文 CR 的日志仅可作历史诊断。训练/测试分别记录 CR (%)、AQL (veh)、AWT (s)，训练另记录 Total/Efficiency Reward 及实际存在的 Risk Model Loss。AQL 为30米区域车辆数，不以停车速度过滤。未进行优化后的真实训练，不能宣称 M1 已优胜。

详细纠正、差异和服务器命令见[当前运行说明](../../plan/p5/README.md)。正式四组可用 `run_experiments.py --variants m1 s0 b0 a_b --execute`，明确标为子集；缺少 mixed 适配仍会阻断完整七组，不会声称子集已完成全部基线。
