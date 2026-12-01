# 原始七组实验配置与运行

当前协议为 `original-v1`，参数正本为[protocol.json](protocol.json)，模型和评价定义见[实现规范](../../research_implementation_plan.md)。实验范围只包括下表七种方法。

当前待验证的风险训练修订在 `online.risk_positive_prior_floor=0.05`：当自然窗口的碰撞标签比例低于 5% 时，仅在风险分类 BCE 中对正例保留 5% 的有效权重。它针对 seed 11 日志中正例约 0.36%、后期预测分数普遍接近零的现象；预测输出不因此成为校准概率。M1、B0、A-B 共用此规则，S0 不使用风险网络，物理奖励和五项评价口径不变。旧权重与新配置不匹配，必须从头训练并在共同测试流冻结评价；目前没有新配置的性能结果。

| 代码 | 方法 | 训练与评价 |
|---|---|---|
| `m1` | 完整 SAC 时空风险模型，固定近期偏置 beta=0.2 | 从头训练并冻结测试 |
| `s0` | 无风险 SAC，无风险预测器和风险奖励 | 从头训练并冻结测试 |
| `b0` | 无空间注意力，仅时间风险器 | 从头训练并冻结测试 |
| `a_b` | 完整模型仅将近期偏置置零 | 从头训练并冻结测试 |
| `ppo` | 无风险连续动作 PPO | 与 S0 同状态、动作边界、基础奖励与预算 |
| `fcfs` | 按控制区到达时间排序的先到先行规则 | 不训练，直接同场景评价 |
| `mixed` | Wang 等（2025）的 Rainbow DQN Go/Stop 与冲突裁决 | 需真实作者算法适配后训练及冻结测试 |

M1 与 A-B 除固定近期偏置外保持一致。B0 移除空间 Encoder 和自车查询注意力读出，保留共同九 token 投影、两层 64 宽时间 Encoder、固定近期偏置和分类器，以八组末步表示的算术均值作为上下文。该对照检验整个空间交互分支。当前主实验不再列入额外固定偏置对照、可学习偏置候选、归一化/初始化消融、超参数敏感性、密度变化或离线校准实验。

## 环境与源码同步

目标环境沿用 Linux、RTX 4090、Python 3.7.12、PyTorch 1.13.1+cu117、SUMO 1.12.0 和原 `SAC_RWB` 环境。源码、配置、`scripts/` 与 `src/` 必须来自同一版本，不要只同步入口脚本。Git pull 只会获取已经提交并推送的文件。`references/` 严格只读，已有运行的源码、权重与冻结哈希不得改写。

当前 original-v1 尚无目标训练或闭环结果。main-v3 的 M1 seed 41 已完成 100,000 决策步，但其模型无固定近期偏置且含额外处理，不能作为这里的完整模型。历史 P0–P4、p5-v2、main-v3 的工具和证据只按旧协议解释。

## 准备整套实验

在项目根目录执行：

```bash
conda activate SAC_RWB
cd /home/lxm/codes/SAC-STGR
python -B scripts/run_experiments.py --output-root "$PWD/plan/p5/runs"
```

服务器项目路径不同则替换 `cd`。该命令默认只准备计划，生成不可覆盖的新目录及 `plan.json`、`jobs.json`、`readiness.json`；不启动训练。计划包含完整七组，学习组训练种子 11/23/37，独立测试为 nominal 需求、3000/3001/3002，每次 3,600 仿真步。FCFS 无训练过程，不把同一规则的重复运行当作训练种子波动。

`mixed` 当前状态为 `requires_author_adapter`，尚未接入真实作者 Rainbow DQN 的训练、检查点和共同场景适配。它不是无风险 PPO 或普通规则策略。整套 `--execute` 在缺少该适配时预检阻断，不会先运行其他组再遗漏 mixed，也不能把准备成功宣称为七组已经实现或完成。

接入并核验作者实现后，整套执行命令为：

```bash
python -B scripts/run_experiments.py --execute --output-root "$PWD/plan/p5/runs"
```

执行前应检查 `readiness.json` 的缺口及实际固定计划。作者适配须保留原论文的 96 维观测、Rainbow DQN、Stop/Go、冲突奖励和等待/排队裁决，记录固定作者源码版本及适配文件哈希。仅填写一份配置清单不能代替方法实现。来源见[原论文](https://doi.org/10.1177/02783649241284069)与[作者代码](https://github.com/daweidavidwang/MixedTrafficControl)。

## 单组准备与训练

单组预检只生成配置、路线隔离场景和哈希：

```bash
python -B scripts/run_candidate.py --variant m1 --seed 11 --prepare-only --output-root "$PWD/plan/review/preflight"
```

预检不运行 SUMO，不证明模型效果。当前入口只接受七个原定标识；缺少协议、未知组别、旧协议或额外组不能被自动猜测和补齐。单个 M1 训练示例：

```bash
tmux new -s sacstgr_train
conda activate SAC_RWB
cd /home/lxm/codes/SAC-STGR
python -B scripts/run_candidate.py --variant m1 --seed 11 --output-root "$PWD/plan/p5/runs"
```

学习组总预算均为 100,000 决策步，每段 1,000 步；重置和无动作仿真步不计入预算。一个决策步可能包含多个车辆动作，不能将其称为固定数量的车辆动作。风险组采用相同 H=10 标签、自然先验加权与风险门控；S0/PPO 不训练或调用风险预测器。PPO 的 on-policy 更新单独记录，不将其强行换算为 SAC 梯度次数。

按 Ctrl+B 再按 D 脱离 tmux；重连后用 `tmux ls` 和 `tmux attach -t sacstgr_train`。不要仅为显示进度重启已有训练；当前模型文件不包含完整 optimizer/replay 恢复状态。

## 输出与训练状态

每次入口创建带 UTC 时间、方法标识与种子的新目录，启动打印绝对路径。准备配置和运行结果不得覆盖已有文件。

- `plan.json`、`environment.json`：本次协议、场景、源码及输入哈希与环境。单组另存 `command.json`；整套保存固定作业矩阵 `jobs.json`、准备状态 `readiness.json`，执行后逐项记录 `commands.json`。
- `scenarios/`：本次独立路线划分场景；正式评价只用 nominal 测试需求。
- 单组 `train.log`、`exitcode`，或整套 `<作业名>.log`、`<作业名>.exitcode`：相应作业的输出与最终退出码。
- `online/<方法>/<种子>/progress.json`：最后记录的阶段、决策步、真实更新次数、UTC 更新时间和预计剩余时间。
- `training.jsonl`：实际训练损失与更新统计。
- `physical-episode-*.jsonl.gz`、`metrics-episode-*.json`：分段物理轨迹及五项训练指标。
- `rewards.jsonl`、`reward-episode-*.json`：实际每步返回奖励和分段汇总。
- 风险组的 `online-data/`：真实动作、结局、H=10 标签及删失记录。
- 最终模型与 `result.json`：完成状态、固定预算、模型哈希、更新次数及推理/训练开销；具体模型文件按方法记录。

将 RUN 设置为本次实际输出的根目录后查看进度，例如：

```bash
RUN=/absolute/path/to/run
watch -n 5 "cat '$RUN/online/m1/11/progress.json'"
```

状态快照不是后台心跳，更新时间停滞时应结合进程与日志核查。SAC 训练成功至少需 `exitcode=0`、`completed=true`、`decision_steps=100000` 和非零 SAC 更新；风险组还需披露真实风险更新及最终门控。风险更新为零或门控未充分启用时，不能宣称完整风险机制得到验证。

## 冻结独立评价

单组训练不自动完成所有正式比较。使用同次准备的 `plan.json` 和该组已完成训练的模型目录，固定预算末点冻结评价，例如：

```bash
python -B scripts/p5_worker.py evaluate --plan "$RUN/plan.json" --variant m1 --seed 3000 --density nominal --model-dir "$RUN/online/m1/11" --output "$RUN/closed-loop/m1/11/nominal/3000" --device cuda
```

其余测试种子为 3001、3002，各学习训练种子均需对应评价。FCFS 不需要模型训练，使用同一测试流。五项指标保持物理车辆对碰撞事件/千出发、区域 AQL、组时间 AWT、车辆时间加权速度和唯一到达数；保留原始事件数、出发分母和未完成车数。每次覆盖相同的 3,600 仿真步。

训练日志只能用于训练诊断，不能代替独立测试；冻结模型在评价前后核验哈希，不按测试结果选 checkpoint。正式报告以训练种子为不确定性单位汇总均值与波动，记录参数量、真实更新次数、推理耗时及训练耗时。安全与效率出现权衡时逐项报告，不加入临时综合分数。

整套执行在全部七组结果齐全后自动重算物理指标，并在本次新运行目录生成 `summary.json`。完整矩阵已有结果但尚无摘要时，可单独核查汇总：

```bash
python -B scripts/summarize_experiments.py --run-dir "$RUN"
```

该工具核对全部作业退出码、模型和物理日志哈希及固定统计时长；缺少任一原定组或结果时拒绝生成摘要，已有 `summary.json` 也不会覆盖。学习组先在各模型内部平均测试种子，再以训练种子汇总均值与标准差；FCFS 的波动单位是测试场景种子。

## 奖励记录与 TensorBoard

逐决策奖励记录 `reward_sum`、`reward_count`、`reward_mean`、全局决策步及段编号；段摘要和训练/评价 `result.json` 保留汇总。只统计实际有动作的返回奖励，无车辆转移时均值为 null。总奖励受车辆转移数量影响，且风险组包含风险惩罚，因此奖励曲线不能独立证明方法优劣。旧 seed 41 没有新增奖励文件，不由物理指标推测回填。

新运行的 TensorBoard 根目录为 `tensorboard_logs/unsignalizedIntersections/`，各次运行隔离。损失横轴为决策步，分段五指标及奖励以段编号或段末决策步记录；无有效风险更新时不虚构风险损失。

```bash
tensorboard --logdir tensorboard_logs/unsignalizedIntersections/ --host 127.0.0.1 --port 6006
```

本地保持 SSH 端口转发后访问浏览器：

```bash
ssh -N -L 6006:127.0.0.1:6006 用户名@服务器地址
```

浏览器地址为 `http://localhost:6006`。已有 JSON 日志可通过 `scripts/tensorboard_live.py --run-dir "$RUN" --variant m1 --seed 11` 转接；事件写入 `$RUN/tensorboard/`，此时需调整 TensorBoard logdir。源码和模型定义变化后不复用旧计划进行新模型评价。

## 共同存储与历史记录

gzip 无损日志和 memmap SAC 回放为共同存储实现，不构成额外实验。回放容量仍为 1,000,000 条，状态/动作/奖励为 float32、终局为 bool，训练时只将抽样批次搬到设备。临时 `replay-cache/` 正常关闭后清理，不是可恢复训练检查点；SIGKILL 或掉电可能留下缓存，清理前须确认进程结束。

风险、事件和物理 `.jsonl.gz` 保留全部窗口、动作、标签、删失与逐步轨迹，摘要和模型独立保存。已结束日志可先只读检查：

```bash
python -B scripts/compress_journals.py --run-dir "$RUN"
```

确认目标运行结束后才以 `--apply` 逐文件压缩、解压并校验，再替换原副本。不会压缩正在增长的日志，不删除模型、结果、源计划或退出码。磁盘映射可能增加 I/O 与耗时，不承诺固定 RAM 或显存收益。

现存 main-v3 seed 41 的无损压缩凭据保留在 `plan/review/efficient-storage-existing-after.json` 与 `efficient-storage-metrics-audit.json`；它们只证明旧数据保留，不证明当前模型有效。Git LFS 大对象历史与工作区大小分别统计，本轮不重写 Git 历史、不清理历史运行、不修改冻结哈希。旧 `accept_p5.py`、`audit_p5.py` 等历史 v2 工具不作为 original-v1 整套研究验收入口。
