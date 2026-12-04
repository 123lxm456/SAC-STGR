# SAC STGR 时空风险引导交通控制

当前补充实验仅运行 PPO：种子 11、23、37，300×1000 决策步训练及同种子 1500 仿真步测试。
独立入口 `scripts/run_ppo_paired.py`，配置 `plan/p5/ppo_paired.json`；完整命令见
[PPO 运行说明](plan/p5/ppo-run.md)。下方 M1/S0 命令保留用于历史追溯，无需重新运行。

存储默认优化：风险样本/事件使用无损 XZ，奖励使用 gzip；物理日志、全部指标频率及精度、权重和 TensorBoard 保留。已有实验的安全迁移、实测空间收益及 SSH 命令见[存储审计说明](plan/review/storage-optimization-20261204.md)。

历史服务器任务仅运行M1和S0，共用训练/测试种子11、23、37。每个种子训练300 Episode×1000决策步（300000步），对应模型仅在相同随机种子下测试一次1500仿真步，共6次训练和6次测试。

参数正本：[plan/p5/m1_s0_paired.json](plan/p5/m1_s0_paired.json)。自动入口：[scripts/run_m1_s0_paired.py](scripts/run_m1_s0_paired.py)，默认`--phase all`，每次训练成功并审计后才执行其对应测试；失败立即停止。所有模型、日志按方法与种子隔离，已有运行目录拒绝覆盖。

```bash
conda activate SAC_RWB
cd ~/Work/LXM/SAC-STGR
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy
RUN="$PWD/plan/p5/runs/m1-s0-300ep-$(date -u +%Y%m%dT%H%M%S%N)"
python -u -B scripts/run_m1_s0_paired.py --phase all --run-dir "$RUN" --device cuda --tensorboard-root "$PWD/tensorboard_logs/p5"
```

训练TensorBoard记录AQL、AWT、CR、Total Reward、Efficiency Reward，以及M1实际发生的Risk Model Loss；S0不补零。每次测试保留1500步物理日志、累计曲线CSV、最终统计和模型哈希；完成后自动输出三个种子的均值及样本标准差（ddof=1）。

详细训练、独立测试、TensorBoard命令及保存路径见[P5运行说明](plan/p5/README.md)。旧P5运行、TensorBoard及results/m1_s0_analysis已清理，其他阶段和references保留。历史单种子/七组配置仅供兼容工具读取，不用于本次任务。算法仍为risk-balanced-20261203，评价reference-cr-v1与共同基础奖励source-reward-v1保持不变。
