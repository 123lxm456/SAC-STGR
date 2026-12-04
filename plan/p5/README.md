# P5：M1/S0三种子、300 Episode与1500步对应测试

当前补充 PPO 基线的独立配置、命令及结果路径见 [PPO 运行说明](ppo-run.md)。下方为历史 M1/S0 方案，无需重跑。

## 固定配置

当前任务入口为`scripts/run_m1_s0_paired.py`，参数正本为`plan/p5/m1_s0_paired.json`，profile为`m1-s0-paired-v1`。仅M1和S0，两组共用11、23、37三个种子。每个种子300 Episode×1000决策步=300000决策步；测试种子与训练种子一一对应，每个模型测试1500仿真步，不使用3×3交叉测试矩阵。训练/测试路线仍分开生成。

算法修订risk-balanced-20261203、指标reference-cr-v1和共同基础奖励source-reward-v1不变。所有风险训练设置只适用于M1；S0不建风险采集器、不训练风险器、不生成虚假loss。旧单种子和七组配置保留兼容，但不用于本次命令。通用run_experiments.py拒绝此profile，防止误生成交叉测试矩阵。

## 一次命令自动完成6次训练与6次测试

先同步本次源码和配置到服务器。在SSH终端执行：

```bash
tmux new -s sacstgr_train
conda activate SAC_RWB
cd ~/Work/LXM/SAC-STGR
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy
RUN="$PWD/plan/p5/runs/m1-s0-300ep-$(date -u +%Y%m%dT%H%M%S%N)"
printf 'RUN=%s\n' "$RUN"
python -u -B scripts/run_m1_s0_paired.py --phase all --run-dir "$RUN" --device cuda --tensorboard-root "$PWD/tensorboard_logs/p5"
```

顺序为M1 seed11训练→对应测试，M1 seed23训练→对应测试，M1 seed37训练→对应测试，随后S0的相同三组。训练退出码非零、产物不完整、模型/协议哈希不一致都会停止，不启动依赖测试。每次执行使用新的RUN，拒绝覆盖已有或半完成任务。本次本地没有启动上述任务。

## 如需将训练和测试分开执行

用下面两条替代上面的`--phase all`。第一条仅完成6次训练；成功后第二条自动审计并加载全部6个对应模型，完成6次测试：

```bash
RUN="$PWD/plan/p5/runs/m1-s0-300ep-$(date -u +%Y%m%dT%H%M%S%N)"
python -u -B scripts/run_m1_s0_paired.py --phase train --run-dir "$RUN" --device cuda --tensorboard-root "$PWD/tensorboard_logs/p5" && \
python -u -B scripts/run_m1_s0_paired.py --phase test --run-dir "$RUN" --device cuda
```

另一个SSH会话执行独立测试时，把RUN设置为训练命令打印的完整路径。已成功完成的测试会重新审计并跳过；存在未完成输出时明确拒绝覆盖。独立测试开始前先检查全部6个训练模型。训练和测试之间不要修改被冻结的源码或协议。

## TensorBoard

另开SSH终端：

```bash
conda activate SAC_RWB
cd ~/Work/LXM/SAC-STGR
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy
tensorboard --logdir "$PWD/tensorboard_logs/p5" --host 127.0.0.1 --port 6006
```

事件按`tensorboard_logs/p5/<RUN目录名>/{m1,s0}-{11,23,37}/`分开。AQL/AWT/CR见`episode/*`，Total/Efficiency Reward见`reward/*`；风险loss原始值见`training/risk_loss`（决策步），真实Epoch均值见`episode/risk_loss_mean`。无风险更新Epoch缺失，不补零。风险批次诊断不是独立验证指标。

## 模型、逐步数据与最终表格

对于方法`method`和训练/测试种子`seed`，本次自动加载：

```text
$RUN/online/<method>/<seed>/actor.pth
$RUN/online/m1/<seed>/risk.pth
```

训练每个模型目录包含300份`metrics-episode-*.json`、300份`reward-episode-*.json`、逐回合`physical-episode-*.jsonl.gz`、`rewards.jsonl`、`training.jsonl`及最终`result.json`。

测试保存至：

```text
$RUN/closed-loop/<method>/<seed>/nominal/<seed>/physical.jsonl.gz
$RUN/closed-loop/<method>/<seed>/nominal/<seed>/test-curves.csv
$RUN/closed-loop/<method>/<seed>/nominal/<seed>/result.json
```

每份physical覆盖从1至1500的所有仿真步，test-curves包含1500行累计AQL/AWT/CR及原始计数分母；无CR分母时留空。AQL单位veh、AWT单位s、CR单位%。所有评价冻结确定性actor，测试期不更新策略/风险模型，不调用风险预测器。

全部测试成功后，根目录自动生成`test-per-seed.csv`（6行）、`test-summary.csv`（2组×3指标的均值与样本标准差，ddof=1）和`summary.json`（含原始逐种子值、完整统计和协议哈希）。每个训练种子仅贡献一次完整测试结果，不把逐步时间点当独立样本；若任一CR未定义，不填零或悄悄丢弃种子。

`--prepare-only --device cpu --run-dir <新的目录>`只准备计划，不启动worker；准备目录不能冒充已完成实验。P0–P4、references、src/scripts及必要配置不参与旧P5产物清理。
