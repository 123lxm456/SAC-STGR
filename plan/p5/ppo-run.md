# PPO 三种子配对基线

独立入口 `scripts/run_ppo_paired.py`，配置 `plan/p5/ppo_paired.json`，只运行 PPO。
历史种子 11、23、37，每种子 300 Episode × 1000 决策步训练和同种子 1500 仿真步冻结测试。
沿用原计数口径：reset、等待观察可能推进额外仿真步，训练决策步不等于 SUMO 总仿真步。

## 自动训练及测试

先同步本次修改到服务器，再执行：

```bash
tmux new -s sacstgr_train
conda activate SAC_RWB
cd ~/Work/LXM/SAC-STGR
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy

RUN="$PWD/plan/p5/runs/ppo-300ep-$(date -u +%Y%m%dT%H%M%S%N)"
python -u -B scripts/run_ppo_paired.py \
  --phase all --run-dir "$RUN" --device cuda \
  --tensorboard-root "$PWD/tensorboard_logs/p5" \
  --reference-run "$PWD/plan/p5/runs/m1-s0-300ep-20261203T090407826661977"
```

顺序：train-11 → test-11 → train-23 → test-23 → train-37 → test-37。
每个训练退出码为 0，预算、300 轮摘要及模型哈希审计通过后才测试。
任何任务或审计失败立即停止，不覆盖已有目录。当前不支持断点续训，失败后保留日志，重训使用新 RUN。

若希望先训练全部模型，再单独测试，下面是替代命令，不与 all 命令重复执行：

```bash
RUN="$PWD/plan/p5/runs/ppo-300ep-$(date -u +%Y%m%dT%H%M%S%N)"
python -u -B scripts/run_ppo_paired.py \
  --phase train --run-dir "$RUN" --device cuda \
  --tensorboard-root "$PWD/tensorboard_logs/p5" && \
python -u -B scripts/run_ppo_paired.py \
  --phase test --run-dir "$RUN" --device cuda
```

独立测试读取 RUN 内冻结的 plan/jobs/reference，首次测试前审计全部三个模型。
成功且通过审计的测试可复用，不重复仿真。运行期间代码、输入及计划须保持不变，worker 会校验哈希。

## TensorBoard

另一个 SSH 终端执行，通过 SSH 本地端口转发访问服务器的 127.0.0.1:6006：

```bash
conda activate SAC_RWB
cd ~/Work/LXM/SAC-STGR
tensorboard --logdir "$PWD/tensorboard_logs/p5" --host 127.0.0.1 --port 6006
```

事件：`tensorboard_logs/p5/<RUN目录名>/ppo-{11,23,37}/`，可同屏比较历史 M1/S0。

## 公平性与数据

准备及执行时核对历史 M1/S0 完成记录、共同输入哈希、训练及 nominal 测试场景标识、种子、预算、
指标和奖励版本，不匹配即停止。历史 plan/summary 必须保留。复用同一场景生成器、SUMO 配置、
路网和控制接口，保持 reference-cr-v1 及 source-reward-v1。PPO 配置的 source-aligned-20261202
表示沿用原 PPO 基线；M1 的 risk-balanced-20261203 涉及风险学习分支，不向 PPO 增加风险损失。

超参数沿用现有 PPO：rollout=1000 决策步、gamma=0.99、GAE lambda=0.95、clip=0.2、
优化 epochs=10、batch=256、学习率 3e-4。网络及其余默认值不变；优化 epoch 不等于环境 Episode。

- TensorBoard：`episode/aql`、`episode/awt`、`episode/reference_cr_percent`、速度、到达数；
  `reward/*` 和 `reward_by_decision/*`；`loss/ppo_policy`、`loss/ppo_value`、`training/ppo_updates`。
  不生成风险损失，不补零。
- `online/ppo/<seed>/`：逐轮指标/奖励 JSON、逐步物理日志 `.jsonl.gz`、`rewards.jsonl.gz`、
  更新日志、初始及最终模型、结果与进度。PPO 不创建 SAC replay 或风险样本。
- `closed-loop/ppo/<seed>/nominal/<seed>/`：`result.json`、`physical.jsonl.gz`、`rewards.jsonl.gz`、
  1500 行累计 `test-curves.csv`。CR 为累计冲突数/累计交叉口进入数×100%，零分母保留缺失；
  AQL/AWT 沿用分组时间均值。
- RUN 内 `test-per-seed.csv`、`test-summary.csv`、`summary.json`：每个种子的完整 1500 步结果，
  均值及样本标准差（ddof=1，n=3），不将时间点当作独立重复样本。
- 保留冻结 plan/jobs/selection、历史对照哈希、任务日志/退出码及 commands。
  沿用压缩，不降采样、不削减精度、不周期性复制模型，不删除 M1/S0 产物。

## 仅准备检查

以下命令只新建准备目录并校验配置及历史场景，不启动训练或仿真。
正式运行须使用另一个新 RUN，准备目录不能直接用于 `--phase all`。

```bash
python -u -B scripts/run_ppo_paired.py --prepare-only --device cpu
```
