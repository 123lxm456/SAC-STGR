# 原方案系统基线的实现与来源边界

2026-11-30。仅涉及原文要求的无风险连续 PPO、FCFS 和 Wang 等混合交通方法；没有增加其他实验组。

## PPO

共享连续动作 PPO，输入与无风险 SAC 相同的 98 维状态，输出 tanh-Gaussian 归一化纵向动作，由共同 runner 缩放到相同物理加速度边界。使用 clipped surrogate、GAE 与价值损失；GAE 按车辆、控制段和回合分开，采样段结束使用下一状态价值，真实终局不 bootstrap。没有风险预测器与风险奖励。实现 `algos/system_baselines.py::PPOAgent`，超参数在配置中固定，不新增调参实验。理论依据：[PPO 原论文](https://arxiv.org/abs/1707.06347)。

## FCFS

`FCFSController.observe` 必须由共同物理 observer 在每个仿真步调用，包括 reset 和无动作步。该钩子记录全部位于控制区且仍在 SUMO 物理车辆清单中的受控车，而不是仅在车辆成为可行动队首时记录到达；已经消失但 Env 尚存的旧对象不会保留到达资格，同 ID 返回时重新计时。`actions` 按控制区首次到达时间排序，同步到达以物理 ID 固定破同分；与路口内占用和本步已放行连接均无冲突时放行，其余使用停止线制动公式和共同加速度限幅。

冲突关系读取实际 SUMO 路网 `junction/request/foes`，以逆位序对应连接 request 索引，并额外阻止同时占用同一入口或合流到同一下游车道。request 索引遵循 SUMO `Node.getLinkIndex` 的算法：依 `junction.incLanes` 顺序，再按该 incoming lane 的 outgoing connection 文件顺序计数；walkingarea 连接按作者库规则跳过。**交通信号的 `linkIndex` 不是 request 索引，不能互换。** 实际路口 334 的 16 条连接存在信号重排，例如 `:334_0_0` 的信号索引为 11、request 索引为 0，`:334_5_0` 的信号索引为 0、request 索引为 5；229/499/332 恰好相同。二级内部车道通过实际 internal connection 链继承所属运动，而非直接用 `intLanes` 查找入口 via。回归以 `sumolib.net` 的 `getJunctionIndex` 和 `areFoes` 独立核对四路口全部连接及两两冲突，并覆盖任意信号索引置换。

不读取任意方位推断的冲突图，不具备请求映射时明确报错。来源：[SUMO 路网请求与连接格式](https://sumo.dlr.de/docs/Networks/SUMO_Road_Networks.html)及本地 `sumolib/net/node.py::getLinkIndex`。这仍是需在目标 SUMO 环境验证的 FCFS 实现，不是已取得指标的实验结果。

## Wang 等（2025）混合交通方法

准确来源为 [Learning to control and coordinate mixed traffic through robot vehicles at complex and unsignalized intersections](https://journals.sagepub.com/doi/10.1177/02783649241284069)，DOI `10.1177/02783649241284069`，IJRR 44(5), 2025；online-first 为 2024。作者仓库：[MixedTrafficControl](https://github.com/daweidavidwang/MixedTrafficControl)。

直接核对作者 [DQN_run.py](https://github.com/daweidavidwang/MixedTrafficControl/blob/main/DQN_run.py) 和 [Env.py](https://github.com/daweidavidwang/MixedTrafficControl/blob/main/Env.py)：论文主实现是共享 Rainbow DQN，96 维交通观测、Stop/Go 离散动作、作者冲突奖励和等待/队列裁决。论文另比较过 PPO，但不能因此将本仓库的无风险连续 PPO 改成二元输出后称为作者主方法。作者训练文件明确配置 51 个 atom、dueling、double Q、prioritized replay 和 512 宽网络；Ray/RLlib 默认参数和作者环境语义也是复现的一部分。

当前没有将完整作者 Ray 训练环境及检查点接入共同场景，所以 `mixed` 保留为必需但待接入的系统基线，状态 `requires_author_adapter`。`require_mixed_adapter` 缺少经过审阅的作者适配器时在启动前报错，不生成伪训练或伪评价结果。配置适配器还必须记录 DOI、Rainbow DQN、96 维观测、Stop/Go、作者奖励与裁决、不可变源码版本和适配器文件 SHA-256，并暴露作者 `train`、冻结 `evaluate`；仅有元数据不算完成复现。适配后仍须核对共同路网、车流、受控范围、动作边界与五项物理指标，逐项披露相对作者设置的公平场景适配。

适配器返回后，共同 runner 还会校验产物合同：训练 `result.json` 必须具有 `completed=true`、`variant=mixed`、`protocol_version=original-v1`、训练 seed、`decision_steps=100000`、`policy_updates>0`、`algorithm=Rainbow DQN` 和 `checkpoint_files`（相对文件名到 SHA-256 的映射）。冻结评价必须使用同一份 checkpoint 映射，更新数为零，记录共同场景、测试 seed、固定 horizon 及五指标；`physical.jsonl` 或 `.jsonl.gz` 必须能够按共享 `PhysicalObserver/audit_physical` 合同重算，并提供物理日志逻辑哈希和实际存储哈希。当前适配器 API 不传入 observer 实例，作者适配器负责调用共享指标实现，不能用只有完成标志的空回执绕过核查。

本文件和单元测试只能说明实现与阻断条件，不证明目标 SUMO/CUDA 已实跑，也不证明 PPO、FCFS 或 mixed 的交通性能。
