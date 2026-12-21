# SAC-STGR v2 实验协议

## 服务器批量运行

先同步本次修改的源码、脚本、测试和配置，包含新增的 `scripts/stgr_v2.py`、`scripts/stgr_v2_batch.py`、`src/sac_rwb/algos/transition_credit.py` 和 `tests/test_stgr_v2.py`。在服务器上用 Bash 和已初始化 Conda 的终端执行。可先进入 `tmux new-session -A -s stgr_v2`。下列命令只需执行一次，批量入口按顺序启动独立进程。请勿同时执行后面的单任务示例。

```bash
(
  set -eo pipefail
  cd ~/Work/LXM/SAC-STGR
  conda activate SAC_RWB
  export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
  RUN="stgr-v2-$(date -u +%Y%m%dT%H%M%S%N)"
  echo "RUN=$RUN"
  python -B scripts/run_mixed_comparison.py preflight --device cuda
  python -B -m unittest discover -s tests -p test_stgr_v2.py -v
  python -B scripts/stgr_v2.py "$RUN" prepare
  python -u -B scripts/stgr_v2_batch.py "$RUN" train --device cuda
  # 可选验证。需要时取消下一行的注释。
  # python -u -B scripts/stgr_v2_batch.py "$RUN" validation --device cuda
  python -u -B scripts/stgr_v2_batch.py "$RUN" test --device cuda
)
```

仅检查任务列表可用 `python -B scripts/stgr_v2_batch.py stgr-v2-preview train --device cuda --list-only`，将 train 替换为 validation 或 test 可查看对应阶段。不要求 prepare。

默认执行 18 个训练任务和 63 个测试任务，共 81 个。两个实验组共享 M1。验证可选，单独执行时增加 63 个任务。验证和测试均先核验全部训练结果及权重，测试不依赖验证结果。各阶段末尾核验任务结果。任务日志位于 `experiments/$RUN/logs/`，训练结果在 `online/<方案>/<种子>/`，评估结果在 `validation/<方案>/<场景>/<种子>/` 或 `test/<方案>/<场景>/<种子>/`。每项有 result.json，评估另有 test-curves.csv。批量入口不合并统计。

请保存终端打印的 RUN。子 Shell 退出后需手动恢复原 RUN 值。任务之间中断可重新执行同一批次对应阶段，已完成的任务经核验后跳过。若存在未完成目录或残留日志，程序会停止并保留现场，不支持自动从半个训练任务恢复。勿删除或覆盖既有结果。协议已绑定运行路径、场景文件、源码和网络，旧计划或已变更源码不能直接续跑。

### 解释范围

- 90 米是末段进口道的被动观测上限。当前四个受控路口的 16 条直接进口道中，5 条不足 30 米，只有 5 条达到 90 米。没有跨上游边拼接历史。以实际记录的有效历史分布判断覆盖。
- v2 CR 以可映射方向组的相邻帧进入计数为分母。现有路网有未映射内部车道，冲突分子与此分母覆盖不完全一致。应保留全网碰撞对、成功到达量和未完成车辆等指标，不将 CR 解释为独立事故概率。
- 当前验证仅评估最终策略，不对候选权重排序，也没有在验证路线单独评估风险模型的概率校准。使用已查看过的测试路线时只能作回归比较。

新入口为 `scripts/stgr_v2.py`。旧的 fresh、ablation、flow-tests 命令继续使用原协议。两版 CR 的分母不同，不能混合计算跨版本改善率。

## 运行方式

在项目根目录使用已配置 SUMO、TraCI、Gym、PyTorch 和 TensorBoard 的环境。Wang 另需原项目指定的 Ray RLlib 环境。以下命令仅展示单任务调用方式，每次调用只执行指定阶段。

```bash
python scripts/stgr_v2.py stgr-v2-study01 prepare
python scripts/stgr_v2.py stgr-v2-study01 train m1 11 --device cuda
# 可选：python scripts/stgr_v2.py stgr-v2-study01 validation m1 11 flow-0 --device cuda
python scripts/stgr_v2.py stgr-v2-study01 test m1 11 flow-0 --device cuda
```

运行名必须以 `stgr-v2-` 开头。prepare 在 experiments 下创建新目录，记录源码、路网、场景摘要及训练计划。后续阶段校验冻结文件，拒绝覆盖已有任务。默认使用 CPU。

训练矩阵包括 m1、s0、b0、a_b、ppo、mixed，各用 11、23、37 三个种子。fcfs 只运行验证和测试。验证和测试分别覆盖七个方案、三个同号种子和 flow-0、flow-1、flow-2，每阶段共 63 个任务。完整比较须报告所有单元。历史测试路线已经参与过问题诊断，本版 test 用于回归比较，正式确认泛化效果还需独立留出路线。

## 训练和评估

- 保留 200 × 1000 决策步。只用 train 划分，将显式发车时刻在一小时内循环平移 0、1200、2400 秒，分别配合 1、2、3 倍需求。额外车辆在一秒内错开发车，周期流同步放大。每九轮对九种组合做一次固定随机排列，最后一组截取到总预算。三档训练倍率是待验证的候选设置。平移不继承原时刻的在途车辆，也不改变路径组成。
- 每个方案在第 e 轮使用相同的 SUMO 种子 seed + 1009 × (e − 1)。车辆动作随机流仍由训练种子初始化。评估使用最终权重，每场 3600 个物理步，含启动和空观测。验证和测试分别用各自的路线划分，均沿用原 flow 需求生成规则。
- reference-cr-v2 按路口和物理车辆 ID 比较相邻物理帧，组内移动或切换方向组不重复计数。离开后再次进入计为新事件。分子仍是原受控路口冲突车辆计数。全网碰撞对、未碰撞到达量等指标保留。
- SAC 系列及 PPO 训练按车辆碰撞开始时刻回溯最近 10 个物理步的动作。每辆涉事车辆每次事件最多分配 10 点成本，权重正比于 exp(−0.2 × (滞后步数 − 1))。该项替换当步碰撞项。离场、缺失和轮次边界终止追踪，未知未来不补造碰撞，记录删失计数。日志按动作原顺序写入，记录学习器实际收到的奖励。评估仍记录 physical-progress-v4 即时物理奖励，Wang 沿用作者奖励，不能直接比较不同目标的总奖励。
- M1、B0、A_B 在可控进口道的 30～90 米范围内收集被动历史，控制区保持 30 米。历史动作缺失编码为 −6，归一化后为 −2，仅用于预测器的历史位置。当前命令必须在 [−3,3] 内。跨路口、方向组、时间断点和重置均隔离。S0 不启用预测器。B0 保留原 RWB 结构，仍有参数量和读出结构差异。
- 风险优化使用事件平衡批次 BCE 加权重为 1 的近期自然批次 BCE，后者使用平滑先验修正概率。原 risk_loss 保留平衡 BCE，新增 natural_bce、natural_brier、objective 和在线精确率。自然训练批次不属于独立验证集。新增预测输入与损失能否改善控制效果仍需实验验证。

## 离线检查

```bash
python -B -m unittest discover -s tests -p test_stgr_v2.py
```

检查使用合成数据和临时目录，不启动 SUMO 或更新模型。
