# SAC-STGR 跨交通需求泛化测试

当前使用 [七方案冻结测试协议与命令](plan/flow-tests.md)。仅运行 `scripts/run_flow_tests.py`，每个方案在三个场景、三个种子下各测试 2,000 个仿真步。以下为历史训练说明，其中旧测试和恢复命令不适用于本轮。

## 历史 M1 / FCFS / PPO 实验

M1、FCFS、PPO 的入口为 `scripts/run_fresh_experiments.py`，正本为 `plan/fresh_experiments.json`，算法版本 `joint-progress-20261208`。后续 w/o risk predictor、w/o spatial interaction、w/o biased attention 使用 [三项消融协议和独立运行命令](plan/experiment-protocol.md)，入口为 `scripts/ablation.sh`。

M1、PPO 各用 11、23、37 三个随机种子从零训练，每种子 200 Epoch×1000 环境决策步，共 200000 决策步。三方案各用同号种子测试一次，每次 1000 仿真步，共 6 次训练、9 次测试。FCFS 不训练。reset 和空观测等待也推进仿真，训练决策步与测试仿真步不混用。

## 根因与优化依据

证据边界：STGR旧原始实验产物已按本次对话前序授权删除。下述判断结合删除前已核查的训练/测试汇总与曲线、当前源码、仍保留的SAC-RWB实验及此前已核查的旧M1 与 w/o risk predictor报告；本轮没有重新计算已删除的原始轨迹，也没有把旧数据写回新实验目录。

既有代码、结果汇总和训练/测试曲线显示，旧 M1 较低的参考 CR 伴随明显等待、速度及吞吐代价。不能从单项 CR、AQL 或总奖励推导全面优势。

1. 旧效率奖励 `(rank-5.5)*a/a_max` 和冲突项 `±10*a/a_max` 依赖动作符号；预检测存在冲突时，负加速度可能持续获得正奖励，而真实车辆仍停车等待。奖励上涨并不保证通行改善。
2. AQL 实为路口前 30m 内车辆数的组时均值，未要求停车；AWT 为各组平均等待的组时均值。参考 CR 为内部路口碰撞车辆报告数/进入计数，不等同于唯一事故率。保持这些评价定义，同时报告全网碰撞事件、出发量、未完成数、速度和去重到达数，避免暴露分母或上游堵塞掩盖问题。
3. 50:50 风险训练输出是判别分数，不是自然碰撞概率。重叠 H10 窗口还可能让同一事故支配训练。低训练 BCE 不能证明校准、独立预测准确性或闭环安全改善。
4. 参考 SAC-RWB 的 train() 在循环中提前返回，实际只更新一次；旧 STGR 每次更新五次，且触发频率与历史参考运行不必相同。名义参数不能代表实际更新预算。共享 SAC 的双 Q、目标网络、自动熵调节和连续动作设计保留，不复制提前返回缺陷。
5. 八组空间 token 是聚合车流，不是周车的连续轨迹。固定近时偏置无法补出车辆级冲突几何、显式公平调度或因果关系；当前 actor 仍使用单步98维观测，时空信息经训练风险塑形影响策略。回放中历史塑形奖励、风险模型漂移及训练/测试路线分布差异仍是限制。

## 已实现修改

保留 M1 的九 token 空间 Transformer、分轴时间 Transformer、自车查询读出、固定 beta=.2 近时偏置、LayerNorm、动作归一化及 H=10 真实结局标签和删失处理。

- 三方案共用 `physical-progress-v4` 基础奖励：`min(1, progress/10)-1 -10*actual_collision`，按实际执行车辆动作计算。正常到达后缺少最终里程读数，终止效率项记0，碰撞代价仍保留。实际进度替代动作符号奖励，不放大奖励值。
- M1 训练另减 `3*gate*max(0, prior_corrected_score-prior)`；自然近期标签窗口先验经平滑，以 `πs/[πs+(1-π)(1-s)]` 修正平衡分数。它依赖稳定类条件分布假设；事件采样、历史样本和策略变化可能破坏假设，因此只是估计，不声称校准。
- 正样本按 `(episode, vehicle, collision_end_step)` 分组，先采样事件再采样真实窗口，减少重叠窗的支配性。记录预测时的先验与分数，在未来标签揭晓后累计滚动 prequential Brier、log loss、召回和误报；删失排除、无类别支持时留空。这是在线前瞻诊断，不是独立留出集结论。
- M1 前2000决策步均匀探索，每10步进行1次SAC更新；Q使用Huber损失，actor/critic梯度范数截断为1，熵系数detach。风险学习率3e-5；有效更新满500次后渐进启用，随后1500次达到全权重。无真实支持则不更新、不补造损失。
- PPO 保持 latent-kl-v4、原网络及优化参数，FCFS 保持规则控制器。三方案同场景、同评价口径和固定预算末点模型，不用测试集选模型。

依据包括 [SAC 原论文](https://proceedings.mlr.press/v80/haarnoja18b.html)与[抽样先验修正研究](https://arxiv.org/abs/1306.3706)。改动不是性能优胜证据。未启动正式训练/仿真；本机无 SUMO/CUDA 目标环境验证，安全/效率权衡仍须新实验检验。

## 日志、公平性与存储

训练 TensorBoard：`episode/reference_cr_percent`、`episode/aql`、`episode/awt`、`episode/mean_speed`、`episode/arrived`、`reward/reward_sum`、`reward/efficiency_reward_sum`，以及 M1 真实更新时的 `episode/risk_loss_mean`。FCFS/PPO 不补造 Risk Model Loss。`reward/common_base_sum` 和 mean 扣除实际风险塑形项，区分共同基础目标和方法训练目标。

测试全部关闭学习风险塑形，使用统一基础评价奖励；总和与每车辆动作均值同时给出，不能仅按总和判断效率。保存完整1000步物理日志、累计曲线CSV和TensorBoard测试曲线。测试TensorBoard先写临时目录，逐步指标与审计结果、时长一致且完整关闭后才原子发布；只有完成标记与轨迹哈希匹配才能复用，写入中断可安全重试，旧的不完整目录不会被静默视为成功。`test-per-seed.csv` 与 `summary.json` 报告各种子指标、均值及样本SD（ddof=1）；缺失不补0。

`plan.json` 冻结源码、协议与场景输入SHA256。测试复算物理日志并核对模型哈希，完成任务只在审计后复用，失败任务不覆盖。训练中断不保留优化器恢复状态，须新建运行。

结果按运行/方案/种子隔离在 `experiments/<run>/online` 与 `closed-loop`；日志位于 `tensorboard_logs/fresh/<run>`。风险样本/事件使用无损XZ，物理和奖励日志gzip；回放float32/bool memmap退出即删除；只保存初始/最终权重及必要失败证据，不生成逐Epoch检查点，不降低指标精度和频率。

## 服务器运行命令

先将修改后的项目同步至服务器。以下一组命令已经包含自动训练和自动测试，无需再单独启动测试：

```bash
tmux new -s sacstgr_train
conda activate SAC_RWB
cd ~/Work/LXM/SAC-STGR
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
RUN="$PWD/experiments/joint-$(date -u +%Y%m%dT%H%M%S%N)"
mkdir -p "$PWD/experiments"
printf '%s\n' "$RUN" > "$PWD/experiments/latest-run.txt"
python -u -B scripts/run_fresh_experiments.py --phase all --run-dir "$RUN" --device cuda --tensorboard-root "$PWD/tensorboard_logs/fresh"
```

`--phase all` 自动按方案/种子执行训练及对应测试，并执行三次FCFS测试。也支持 `--phase train` 后接 `--phase test`，但不需要重复执行已经完成的测试。已有完成结果会审计后复用。

另一个 SSH 窗口启动 TensorBoard：

```bash
conda activate SAC_RWB
cd ~/Work/LXM/SAC-STGR
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy
python -m tensorboard.main --logdir "$PWD/tensorboard_logs/fresh" --host 127.0.0.1 --port 6006
```

本地端口转发（替换 USER@SERVER）：

```bash
ssh -N -L 16006:127.0.0.1:6006 USER@SERVER
```

访问 [TensorBoard](http://127.0.0.1:16006)。本地功能验证见 `plan/verification-20261208.json`，清理记录见 `plan/cleanup-20261208.json`。当前源码与实验配置通过本仓库版本管理恢复，不依赖仓库外的临时恢复目录。当前提交不包含历史训练、测试及模型产物。


## Python 3.7 TensorBoard 异常恢复

如果旧版本在 `pending.rename(event_dir)` 后由 `TemporaryDirectory.cleanup()` 报 `FileNotFoundError`，这是 Python 3.7 对已重命名临时目录的清理兼容问题。修复版显式创建临时目录，仅在原临时路径仍存在时清理，不删除已经发布的 TensorBoard 目录。

该报错发生在对应模型训练和冻结测试成功后。当前版本同时包含下述 FCFS 修复；从已发布旧版恢复时，统一使用下方 `repair_fcfs_run.py`，可兼容原始 runner 及已经执行过日志修复的 runner。不要再次新建 RUN，也不要删除模型。旧的 `--resume-logging-fix` 只处理 runner 哈希，不能单独迁移 FCFS 源码。

## FCFS 路线与车道映射异常恢复

旧 FCFS 假设当前车道与下一路线边始终对应唯一连接。真实网络 `229357869#5` 的 0/1 车道直行、2/3 车道左转；换道尚未完成时，该查表可能为空，多出口连接也可能不唯一。修复优先保留原有唯一映射，在不能唯一映射时查询 SUMO 首个 upcoming link，严格核对内部 via、下游车道和路线边；旧版 TraCI 使用明确的 best-lane offset 与 continuation。若客户端有 getNextLinks 但旧版 SUMO 服务端拒绝变量 0x33，则只在该明确的不支持响应下切换到 best-lane 查询，并缓存能力检查结果；其他 TraCI 错误继续抛出。无法验证仍报出带上下文的错误，不随意选择连接。先到先服务、占用冲突、合流冲突和加速度规则不变。

先停止旧进程，在同一 conda 环境、项目路径和 TensorBoard 根目录中执行：

```bash
conda activate SAC_RWB
cd ~/Work/LXM/SAC-STGR
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
RUN="$PWD/experiments/joint-20261208T141950408833973"
git -c http.proxy= -c http.version=HTTP/1.1 pull --ff-only origin main &&
python -u -B scripts/repair_fcfs_run.py --run-dir "$RUN" --tensorboard-root "$PWD/tensorboard_logs/fresh" &&
python -u -B scripts/run_fresh_experiments.py --phase all --run-dir "$RUN" --device cuda --tensorboard-root "$PWD/tensorboard_logs/fresh"
```

恢复工具兼容原始版本及已完成第一版 FCFS 修复的运行，保留第一版备份、审计和归档；第二版单独保存原计划与归档，不覆盖两次失败证据。工具仅接受已知发布版本的源码哈希，验证其他源码、协议、场景和冻结任务均未变化；备份原计划并记录 `fcfs-movement-v2-fix.json`。只迁移 FCFS 映射及已知 runner 兼容修复，训练预算、奖励、指标与模型不改。已有 FCFS 尝试（含可能成功的旧版测试）、对应日志/退出码/TensorBoard 和依赖它们的汇总，全部原样保存在本次运行内 `superseded-attempts/fcfs-movement-v2/`；不删除失败证据，不混用两版 FCFS 结果。归档中断可重复执行恢复工具，迁移完成后重复执行不会归档新的测试结果。

随后 `--phase all` 审计并复用已完成的 M1/PPO 训练和测试，重跑 FCFS，继续未开始的 PPO 任务，最终重建三方案汇总。训练中断仍不支持从部分权重续训，不能用本工具跳过训练审计。新运行不需要恢复步骤，直接执行上方正常运行命令。

本次服务端兼容回归验证见 `plan/verification-fcfs-server-compat-20261209.json`。本地仅运行功能与审计测试，不启动正式训练或 1000 步实验；服务器恢复后的结果才是新的 FCFS 测试证据。
