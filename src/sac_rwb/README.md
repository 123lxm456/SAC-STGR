# SAC STGR 活跃实现

当前协议为 `original-v1`，只包含 M1、S0、B0、A-B、无风险 PPO、FCFS 和 Wang 等混合交通方法。M1/B0/A-B 在 `algos/original_models.py` 定义，由 `algos/p5_models.py` 按协议版本创建。M1 固定近期偏置 0.2，A-B 仅将偏置置零；B0 去掉空间编码及注意力读出，保留时间编码与均值上下文。S0 不训练或调用风险器。

当前入口为仓库根目录 `scripts/run_candidate.py`（单组）和 `scripts/run_experiments.py`（固定整套）。PPO 与 FCFS 定义在 `algos/system_baselines.py`；mixed 尚需真实作者 Rainbow DQN 适配，缺失时明确阻断整套执行。完整参数、共同奖励及评价定义见[实现规范](../../research_implementation_plan.md)，运行见[P5 说明](../../plan/p5/README.md)。

`main_risk.py` 保留历史 main-v3 模型及当前共用的缓冲和损失工具；其无偏置 M1 不会被当前协议选中。原 `train_sac.py`/`test_sac.py` 保留 P0–P4 接口及默认旧奖励，不是当前执行入口。已有权重、轨迹与冻结哈希不改写；所有新运行分目录保存，`references/` 严格只读。
