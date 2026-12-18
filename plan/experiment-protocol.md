# 原消融训练协议

当前测试使用 [三档交通需求冻结测试协议](flow-tests.md)。以下命令仅供追溯历史训练。

M1、FCFS、PPO 和 Wang 已完成。三项消融以 `experiments/joint-20261208T141950408833973` 的 M1 为参照，由 [fresh_experiments.json](fresh_experiments.json) 派生单方案任务。运行前核对已完成 M1 的协议摘要、场景输入及路线，保留原有结果。旧版 300 轮和 1500 步入口不适用。

| 实验名称 | 干预 | 可解释范围 |
|---|---|---|
| w/o risk predictor | 关闭风险采集、预测、更新及奖励塑形，保留 SAC 与实际碰撞惩罚 | 风险反馈分支整体贡献 |
| w/o spatial interaction | 将 M1 风险网络替换为 SAC-RWB 统一框架适配版，取消显式空间注意力和自车查询 | 比较两种风险建模架构的整体效果，不能单独归因于空间交互 |
| w/o biased attention | 固定近期偏置系数从 0.2 改为 0 | 在保留位置编码、有效步掩码和空间交互时，近期偏置的条件贡献 |

新版协议为 `m1-ablation-200-rwb-v2`。w/o spatial interaction 使用 `sac-rwb-adapted-v1`，每步拼接 98 维状态与 1 维动作，采用原版 128 维嵌入、正弦位置编码、两层四头时间 Transformer、2048 维前馈层、β=0.2 和末步 128→128→64→1 分类器，保留原版 dropout。动作除以 3 和左填充掩码沿用 M1。整向量投影仍可混合不同车流信息，英文名称中的 spatial interaction 指显式空间注意力。输入表示、容量与分类器也随架构改变。论文表格须同时注明 SAC-RWB 适配版。旧九 token 均值读出的 w/o spatial interaction 只供历史协议使用，不能混用权重或汇总。

三组均从零训练。每种子 200 × 1000 决策步，前 2000 步均匀探索，从第 2000 步起每 10 步更新 SAC 一次，共 19801 次。沿用 98 维状态、256 宽度、批量 256、折扣 0.99、actor 和 critic 学习率 0.0003、初始熵系数 0.12 与自动调节、Huber 损失和梯度裁剪。w/o spatial interaction 和 w/o biased attention 使用 M1 的 H10 监督、事件平衡采样、批量 128、学习率 0.00003、500 次有效更新门槛和 1500 次渐进启用。风险更新机会相同，实际更新次数按真实样本支持记录。

11、23、37 各自训练后用同号种子在 nominal 1.0 下测试 1000 仿真步。只用末点 actor，核验对应检查点，关闭学习和风险塑形。沿用 physical-progress-v4 与 reference-cr-v1，报告参考 CR、AQL、AWT、平均速度、到达量、碰撞对事件、每千出发车辆碰撞事件及统一评价奖励总和和均值。保留逐种子值，按三个种子等权计算均值与样本标准差（ddof=1），缺失不补零。比较时按同号种子与 M1 配对，训练奖励含不同塑形项，不能直接用其总和判定优劣。三项比较均为给定其他模块时的条件效应，不能推断交互效应或叠加贡献。

## 服务器命令

在服务器 `sacstgr_train` 会话中分别执行以下三行。每行自动激活 M1 的 SAC_RWB 环境并串行完成三个种子的训练与测试。

```bash
bash ~/Work/LXM/SAC-STGR/scripts/ablation.sh "w/o risk predictor"
bash ~/Work/LXM/SAC-STGR/scripts/ablation.sh "w/o spatial interaction"
bash ~/Work/LXM/SAC-STGR/scripts/ablation.sh "w/o biased attention"
```

每次在 `experiments/ablation-<标识>-<UTC时间戳>/` 新建目录。运行标识依次为 `s0`、`b0-rwb`、`a_b`。根目录保存 plan.json、jobs.json、逐任务日志及退出码、test-per-seed.csv 和 summary.json。内部方案代码仍为 `s0`、`b0`、`a_b`，训练目录为 `online/<方案代码>/<种子>/`，测试目录为 `closed-loop/<方案代码>/<种子>/nominal/<种子>/`。TensorBoard 位于 `tensorboard_logs/fresh/<运行目录名>/`。失败即停，重跑新建目录，保留失败证据。
