# 三档交通需求冻结测试

唯一入口为 `scripts/run_flow_tests.py`。使用原 flow-0 的 train 划分训练得到的末点模型。flow-0 测试仍用 joint 的 test-nominal 划分，训练和测试路线集合不同。历史训练协议中的 1000 步参与权重来源校验，原样保留。本次测试步数由新入口的 STEPS 和运行计划中各场景的 evaluation_steps 指定。不得根据 flow-1 或 flow-2 选择权重、调整超参数或变更交通需求。

## 预先固定的需求

|场景|目标倍率|两条周期流各自的辆/小时|显式车辆|周期车辆|计划总量|
|---|---:|---:|---:|---:|---:|
|flow-0|1|100|5921|112|6033|
|flow-1|0.75|75|4446|84|4530|
|flow-2|1.25|125|7398|140|7538|

表中按 [0, 2000) 秒计数。flow-0 复用原测试 XML。flow_03、flow_05 从第 1 秒到 86400 秒，间隔分别按场景取 36、48、28.8 秒，车道 free，出发速度 10 m/s。周期车辆仅占基准计划需求的 1.86%，单改周期流难以形成全网需求差异。因此以基准为中心预设对称的 ±25% 扰动，同步调整显式车辆。按完整边序列分组，保持组内原始顺序，每四辆在低需求下去掉第四辆，在高需求下复制第四辆并安排在第三、四辆发车时刻的中点，添加唯一 ID。尾组不足四辆保留。组内取整和窗口边界使实际计划比例略偏离目标。固定需求文件跨种子及方法共享，避免额外抽样噪声。该设计改变了局部车头时距，不能解释为只改变实测密度的因果实验。

仅重定位配置中的路网和路线文件路径。保留原路网、信号、车辆参数、控制范围和各策略自身的观测与动作机制。每任务单独进程，从 reset 起连续计满 2000 个物理步，包含启动及空观测。各模型按训练种子与 SUMO 种子同号配对，均取 11、23、37。FCFS 无训练权重。三种子同时改变模型初始化与仿真随机性，不能分离二者方差。

## 模型位置

路径为 `experiments/<运行目录>/online/<代码>/<种子>/`，逐项校验训练完成标志、200000 决策步、协议和最终文件 SHA-256。

|方法|运行目录|代码|文件|
|---|---|---|---|
|M1|joint-20261208T141950408833973|m1|actor.pth、risk.pth|
|PPO|joint-20261208T141950408833973|ppo|actor.pth|
|Wang|wang-common-200-v1|mixed|checkpoint.pkl|
|去风险预测|ablation-s0-20261216T121037410995Z|s0|actor.pth|
|去空间交互（RWB 适配）|ablation-b0-rwb-20261217T015456962014Z|b0|actor.pth、risk.pth|
|去注意力偏置|ablation-a_b-20261217T122904084226Z|a_b|actor.pth、risk.pth|

风险权重随原评估器加载校验，测试不启用风险奖励塑形。Wang 使用原 common 执行模式和 flexible 机制，关闭探索。各方法使用共同物理日志复算指标，奖励不跨方法比较。

## 服务器执行

在已同步源码和原始训练目录的服务器上进入会话。已在会话内时跳过第一行。

```bash
tmux new-session -A -s sacstgr_train
(
  set -e
  cd ~/Work/LXM/SAC-STGR
  conda activate SAC_RWB
  unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy
  export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
  RUN="$PWD/experiments/flow-tests-$(date -u +%Y%m%dT%H%M%S%N)"
  echo "$RUN"
  python -u -B scripts/run_flow_tests.py --device cuda --run-dir "$RUN"
)
```

单独执行 `python -B scripts/run_flow_tests.py` 只做内存场景生成与文件预检，不导入仿真器。不指定模型选择参数，固定运行全部 63 项。新目录已存在则拒绝执行。失败即停，保留现场和 job-XX.log，编号从 00 起，按 plan.json 的 jobs 顺序对应。

## 输出和统计

每次在 RUN 内保存 plan.json 和 scenarios/<场景>。各任务在 `closed-loop/<代码>/<场景>/<种子>/` 保存 result.json、物理日志、test-curves.csv 和 TensorBoard。FCFS 代码为 fcfs。全部完成后写出 test-per-seed.csv 和 summary.json。逐方法逐场景对三个种子的终点值等权取均值和样本标准差（ddof=1），缺失时报告有效 n 并留空汇总，不补零。

沿用 reference-cr-v1。CR 为路口碰撞车辆报告数除以进入计数的百分比，AQL 为 30 m 内车辆数的组时均值，AWT 为组平均等待时间的时均值。同时报告平均速度、出发、到达、成功到达、未完成、完成比例、碰撞对事件、每千辆出发碰撞事件及碰撞车辆比例。计划发车量不保证车辆实际进入路网。另以每步全网车辆数的时间均值除以路网 XML 全部车道长度之和（含内部车道，共 810.65382 车道公里）报告全网平均密度，不能代表局部路口密度。
