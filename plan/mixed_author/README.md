# Wang 方法集成、适配差异与运行说明

状态：代码与功能验证；未启动正式三种子训练或 1000 步测试。

## 来源与保留内容

论文 DOI：10.1177/02783649241284069。实现来源为用户提供的
`MixedTrafficControl-main`，仓库 https://github.com/daweidavidwang/MixedTrafficControl 。
该目录未提供 Git 元数据，故不虚构 commit；`source_manifest.json` 保存逐文件 SHA256
及其聚合来源修订。原目录保持不变。本集成为独立适配实现。

保留共享 `DQNTorchPolicy`、C51 51 atoms、Dueling、Double Q、PER 50000/alpha=0.5、
`noisy=False`、`n_step=1`、DQN 分支 [512,512,512]、RLlib 2.5.0 默认
特征网络 [256,256]/tanh。实际模型和完整继承配置在训练开始时分别输出
`network.txt`、`effective-rllib-config.json`。不将普通 DQN 或 SAC 冒充作者算法。

保留 100m RV 队列观测、200s 等待截断、8×10 二值占用、ego 方向旋转；
状态为 96 维，不直接截取当前 SAC 的 98 维输入。占用格按作者 floor 索引重算。

保留源代码实际返回的奖励：Go 为下一时刻本方向归一化平均等待，Stop 为其负值；
Go 被冲突规则拦截再扣 1。源码计算但未返回的 globalreward 不加入目标。
进入路口终止一个车辆控制片段；到达/离开受控方向为 0，移除无后继为 -1。
回放存策略请求动作，而非屏蔽后的执行加速度。n_step=1，不串接不同车辆或 reset。

## 适配差异登记

| 项目 | 作者源码/论文 | 本实现 | 理由与影响 |
|---|---|---|---|
| 方向旋转 | 源码 modulo 7，漏方向并重复 | modulo 8 | 修正八方向排列错误；不保留信息缺损 |
| 冲突规则 | 论文描述等待/队长优先级；源码 flexible 为最大平均等待方向查前3格、其余查前8格 | 保留源码 flexible，包含最后方向覆盖并列的处理 | 没有虚构等待/队长加权公式；不是 control_agent.py 规则控制器 |
| 测试机制 | DQN_eval.py 设置 off | 主适配训练和测试均 flexible/on | 保留作者安全机制，避免只给出关闭机制的弱基线；清楚标记适配版本 |
| 执行器 | Go 下发100；Stop 为距停止线扣3m后的距离制动，近距离-100 | common 模式最终限制 [-3,3]，保留制动目标 | 与 M1/PPO/FCFS 共同执行限制；可能改变行为，不声称完全物理复现 |
| 忠实性参考 | 原速度目标执行 | author 模式保留100/原制动 | 独立协议、独立目录；不混入共同执行限制主表 |
| 仿真与流量 | 原仓库配置 | 冻结旧实验路网/路由，1s/10m/s、RL=1.0 | 复用实际已有场景；保留100m作者观测，不把公共指标区扩大 |
| 仿真计数 | 原 step 隐式跳过空 agent；Ray iteration | 显式收集200×1000非空车辆批次 | 与旧实验交互预算一致；另记 SUMO步和车辆transition |
| 更新调度 | 原并行worker/报告iteration影响更新频率 | 单采集环境；1000决策warmup后每决策一次32样本更新 | 可审计、无采样超额；199000更新，不宣称等算力或逐iteration复现 |
| 随机性 | 原入口未完整设置seed | Python/NumPy/Torch/SUMO共同seed | 11/23/37，与已有运行一致 |
| 冲突指标 | 请求被规则拦截 | 作者拦截独立记录；公共字段只含真实碰撞 | 防止将规则拒绝次数和物理碰撞混为同一CR |
| 奖励对比 | 作者等待/冲突奖励 | 原训练奖励保留；另记physical-progress-v4旁路奖励 | 不以共同进度奖励替代作者目标；总训练reward不可跨方法排优 |
| 恢复 | 默认Ray checkpoint不含回放 | 每Epoch原子checkpoint含回放、优化器、target、探索及随机状态 | 仅在Epoch边界恢复；失败中的片段保留，不计入已完成预算 |

主实验名称为 **Wang author-code adaptation (mechanism on, common actuator)**。
它不是目标论文表II数值的精确复现，也不是未标识的全新仲裁算法。
恢复时从最后完成的Epoch继续；SIGINT或断连时当前未完成Epoch需重做。

## 冻结实验与公共统计

只读引用 `experiments/joint-20261208T141950408833973` 的 M1/PPO/FCFS。
该运行的源码、plan、结果和场景不就地修改。新profile为 `mixed-author-200-v1`，
由独立runner验证，不改旧fresh profile或旧哈希清单。

- 三训练种子11、23、37，每种子200 Epoch×1000非空批次=200000决策。
- 最终预算checkpoint，同号种子各测试1000物理步；包含reset/idle，不另加warmup。
- nominal=1.0；复用route XML字节，不能仅设置两条100veh/h而遗漏显式背景车辆。
- 4路口×8方向=32组。公共AQL/AWT为30m区域group-time平均、空组为0。
- 速度为vehicle-time平均；参考CR为内部实际碰撞车辆逐步计数/内部组进入计数。
- 同时记录物理碰撞对事件、每千出发车事件、无碰撞完成、出发与未完成数。
- 每种子先完整聚合，再三种子等权mean±sample SD(ddof=1)，不做时间点伪重复。
- 原训练总reward、Wang训练总reward不同义；比较使用共同物理指标。

prepare仅创建新目录，改写复制后的sumocfg输入绝对路径；route/network内容不变。
正式运行前verify检查新源码哈希、场景、旧结果引用与公共物理核心哈希。
旧实验源码清单中的system_baselines.py因新增loader分支而不同属于已披露集成变更，
不得为让旧runner通过而重写旧plan；使用本新增runner。

## SSH + tmux 命令

在服务器激活原实验Python环境，确保 `ray==2.5.0`、Torch、Gym/Gymnasium、
TraCI、sumolib、lxml、TensorBoard和SUMO可用。不要升级原环境以追逐最新版。
preflight记录SUMO服务端版本，不能以TraCI客户端版本代替；本地功能检查不证明
服务器运行时已经一致。下面的prepare/preflight不训练；train/test为明确启动操作。

```bash
cd /home/lab2439/Work/LXM/SAC-STGR
conda activate SAC_RWB
python scripts/run_mixed_comparison.py preflight --device cuda
python scripts/run_mixed_comparison.py prepare --run experiments/wang-common-200-v1
python scripts/run_mixed_comparison.py verify --run experiments/wang-common-200-v1
```

训练三个种子（顺序运行；每次执行均先验证冻结计划）：

```bash
tmux new -s wang-train
cd /home/lab2439/Work/LXM/SAC-STGR
conda activate SAC_RWB
set -o pipefail
CUDA_VISIBLE_DEVICES=0 python -u scripts/run_mixed_comparison.py train \
  --run experiments/wang-common-200-v1 --device cuda \
  2>&1 | tee experiments/wang-common-200-v1/train-console.log
# Ctrl-b d 退出会话但保持运行；tmux attach -t wang-train 重新连接。
```

中断后在新的tmux会话运行相同命令，增加 `--resume`，日志用新文件名：

```bash
CUDA_VISIBLE_DEVICES=0 python -u scripts/run_mixed_comparison.py train \
  --run experiments/wang-common-200-v1 --device cuda --resume \
  2>&1 | tee experiments/wang-common-200-v1/train-resume-console.log
```

已完成种子会验证后复用；未完成种子从最后完整Epoch恢复。`--seed 11`可仅运行指定种子。
不要同时对同一run启动多个worker：入口使用进程锁，防止互相覆盖。

训练完成后单独启动冻结测试和汇总：

```bash
tmux new -s wang-test
cd /home/lab2439/Work/LXM/SAC-STGR
conda activate SAC_RWB
set -o pipefail
CUDA_VISIBLE_DEVICES=0 python -u scripts/run_mixed_comparison.py test \
  --run experiments/wang-common-200-v1 --device cuda \
  2>&1 | tee experiments/wang-common-200-v1/test-console.log
python scripts/run_mixed_comparison.py summarize --run experiments/wang-common-200-v1
```

测试只读模型，禁止更新；checkpoint哈希/权重、1000物理步和日志重算均验证。
发生失败的测试目录保留，入口拒绝覆盖；不要将其当完成结果或删除后冒充无失败运行。

TensorBoard独立会话：

```bash
tmux new -s wang-tb
cd /home/lab2439/Work/LXM/SAC-STGR
conda activate SAC_RWB
python -m tensorboard.main --logdir experiments/wang-common-200-v1/tensorboard \
  --host 127.0.0.1 --port 6007
```

本机另开终端：`ssh -N -L 6007:127.0.0.1:6007 <你的SSH主机别名>`，打开
http://127.0.0.1:6007 。学习器按decision_steps显示，物理/奖励汇总按Epoch显示，
测试曲线横轴为从1开始的累计物理步。
每种子每次启动对应一条连续TensorBoard run；恢复启动另建attempt，避免把回滚的
未完成Epoch日志混入恢复后的轨迹。正式聚合仅使用checkpoint中的已完成Epoch清单。

可选作者原执行参考：另行prepare `--execution author --run experiments/wang-author-execution-200-v1`。
该轨道需要独立训练；不得拿common执行训练的模型换执行器后声称原算法完整复现。
此额外参考未自动启动。

## 功能验证与能力审计

`python tests/test_mixed_author.py`：96维、100m/30m隔离、floor网格、8方向、
下一时刻奖励、柔性屏蔽、真实C51/PER更新、target/优化器/回放恢复、路径和冻结保护。
真实学习器检查需要ray2.5；缺少该依赖会显式skip，不算完整验证。

`python scripts/check_mixed_author.py`：未训练策略、默认128物理步、不做梯度更新，
只写新tmp目录，检查真实SUMO执行、reset/idle、物理日志重算和冻结权重。
`--execution author`检查独立原执行参考。两者都不产生正式性能结论。

技能：使用verification约束完成声明；输入为已研读文献、作者源码、冻结plan、
运行结果与公共指标实现；产物为隔离适配模块、runner、行为/真实框架检查和本说明。
不重新分析旧论文结果，不修改旧计划/图表/数据。服务器精确运行时和正式训练收敛
尚待用户执行命令后确认；功能检查不能替代正式实验。
