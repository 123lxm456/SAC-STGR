# SAC-STGR 主方案框架图：源码一致性与设计依据

## 版本与审阅边界

本图对应 `plan/fresh_experiments.json` 的 `original-v1 / joint-progress-20261208 / m1`，核查日期为 2026-12-12。以当前调度入口及模型工厂的实际分支为准，不把 `MainRiskPredictor`、历史 `train_sac.py` 或存档实验当成当前主方案。

本次通过文件清单检查项目 4575 项文件路径，其中当前项目 188 项、历史归档 538 项、生成物 3849 项。对 719 项项目及归档文本读取完整内容并做结构/语法扫描，其中 318 个 Python 模块提取了定义、导入和行号，未发生解析错误。人工语义核对重点是下列主方案调用链；自动扫描不等于对每个文件逐行人工理解。生成日志、二进制权重与外部依赖不作为算法模块依据，未声称逐项解释所有生成数据。详见 `project_inventory.json`、`python_structure.json`、`file_review.md`。

未收到当前硕士开题 PPT 的路径或附件，因此交付的是独立 16:9 框架页，采用白底、深蓝标题、低饱和蓝绿及少量橙紫色。不能声称已与原 PPT 的母版、字号或配色逐项匹配。

## 主方案调用链

`run_fresh_experiments.py` → `p5_worker.py::_train` → `create_p5_predictor(m1, original-v1)` → `OriginalRiskPredictor(m1)` → `OnlineSpatioTemporalRiskPredictor` → `SpatioTemporalRiskPredictor`。

风险运行链：`OnlineRiskRuntime.score` → `JointRiskBuffer.add/get_sequence/record_scores` → 风险网络前向；执行链：`Env.step` → `step_once` → `SUMO.accl_control` → TraCI `slowDown` → 物理仿真步 → `collector.observe`。

学习链分开：H10 已揭晓真实标签 → `JointRiskBuffer.sample` → `isolated_balanced_update`；塑形奖励与后继状态 → SAC replay → `SAC_countinuous.train`。风险前向在 `torch.no_grad()` 中运行，网络间没有端到端反向传播。

## 模块逐项对应

| 图中模块 | 实际实现与语义 |
|---|---|
| SUMO 交通环境 | `scripts/p5_worker.py::env_config`、`Env.py`、`core/sumo_interface.py`。当前环境配置四个路口，路灯设为通行状态；图用无信号交叉口抽象表示控制场景，不画虚构传感器。 |
| 单步 98 维观测 | `Env.step_once`：距离、速度各 1 维；八组队列、等待各 8 维；八组路口内部十格占用共 80 维。八组对应四向直行与左转，并按自车方向重排。 |
| 共享 SAC Actor | `sac/utils.py::Actor`；`p5_worker.py::_train`。两层 256 隐层 MLP，输出高斯均值和 log 标准差，重参数化采样后 tanh。所有当前受控车辆共享网络。初期 2000 决策步以均匀探索替代 Actor 动作。 |
| 连续纵向动作 | Actor 的归一化动作 `u` 乘 `env.max_acc=3`，得到加速度指令。`accl_control` 将目标速度设为 `max(0,v+a*Δt)` 并调用 `slowDown`。这是下发指令，不是实测加速度。 |
| 10 步历史 | `RiskExperienceBuffer.add/pad_sequence/get_sequence`；`OnlineRiskRuntime.score`。按物理车辆维护状态与实际下发动作，左补零与 bool 有效位掩码。非连续步或控制上下文改变时重建历史。 |
| 异构字段编码 | `OriginalRiskPredictor.encode_fields` + `SpatioTemporalRiskPredictor.split_fields`。自车 3 维为距离、速度、动作/3；每组车流 12 维为队列、等待、十格占用。分别线性投影至 64 维、LN，添加九个 token 的可学习身份嵌入。 |
| 空间交互编码 | `encode_spatial`，按 `[B*T,9,64]` 在每个时刻使用 1 层、4 头 TransformerEncoder。是九个 token 的稠密注意力，不是显式车辆冲突图 GNN。 |
| 时间演化编码 | `encode_temporal`，按 `[B*9,10,64]` 沿每个 token 的历史使用 2 层 TransformerEncoder，含正弦位置编码、padding mask、固定 `β=0.2` 近时偏置。只访问当前及过去历史，图不声称采用三角因果掩码。 |
| 自车查询读出 | `readout`。选取最后时刻，ego 作 Q，八组 flows 作 K/V；拼接末时刻 ego 与 context。当前实现并非时间平均池化，也不对全部时空 token 直接池化。 |
| 风险分数 | 分类头为 `128→64→1`、ReLU、Sigmoid，输出一车一个分数。平衡采样下的判别分数不能标为已校准的自然碰撞概率。 |
| H10 真实结局 | `HorizonRiskBuffer.observe`。执行后跟踪 `(t,t+10]` 内该车的全网物理碰撞，碰撞优先；正常到达或完整十步无碰撞为负。离开控制区不等于安全终止。异常消失、重置、收集结束等为删失，不纳入分类训练。 |
| 风险样本池 | `JointRiskBuffer._write/sample`，样本包含历史、动作、mask 与真实标签；正样本先按 `(episode,vehicle,collision_end_step)` 分组选择事件，再选真实窗口。与负样本组成 50:50 批次。真实样本不足时跳过更新。 |
| BCE 监督更新 | `isolated_balanced_update`，独立 RNG 下平均 BCE、梯度裁剪、AdamW。当前 joint 分支不使用历史的 prior-weighted BCE；学习率由当前协议设为 3e-5。 |
| 风险奖励塑形 | `JointRiskBuffer.smoothed_prior`、`prior_probability`、`p5_worker.py::_train`、`physical_reward`。近期已揭晓自然标签先验平滑为 `π=(n₊+1)/(n+2)`；风险输出经过赔率修正后减去背景先验，只惩罚正超额部分。 |
| 经验回放 | SAC 保存 `(s,u,r,s_next,dw)`，动作是归一化 `u`，奖励已经包括当时的风险塑形；回放中不重新计算历史奖励。当前为磁盘 memmap，但图省略存储介质细节。 |
| SAC 参数更新 | `sac/SAC.py::train`：双 Q 的 Huber TD 损失、最小目标 Q、策略优化、自适应 α、Polyak 软更新，当前每触发 1 次真实 SAC 更新；策略/Q 梯度裁剪。 |
| 冻结测试 | `p5_worker.py::evaluate` 的 original-v1 分支：确定性 Actor，`runtime=None`、风险输入为 0、无风险模型/SAC 更新。 |

## 连线核对

| 连线 | 对应数据或机制 |
|---|---|
| 环境 → 观测 → Actor | 环境返回每个虚拟控制 ID 的当前观测；按批次传入共享 Actor。 |
| Actor → 纵向动作 → 环境 | 高斯策略的 tanh 输出经 ×3 映射；动作原样下发，不画动作候选搜索或风险阈值筛选。 |
| 观测、下发动作 → 历史 | `runtime.score` 在仿真前将本步状态、动作追加到物理车辆历史。 |
| 历史 → 字段编码 → 空间 → 时间 → 自车查询 → 风险分数 | 与 `forward` 中真实调用顺序一致。 |
| 环境 → H10 结局 → 样本池 | 先确认动作已执行，再逐仿真步揭晓标签；序列与标签按 staged/pending 窗口关联。 |
| 样本池 → BCE → STGR 区域 | 仅更新风险网络参数 θ，箭头指向整个风险区域，不暗示只更新其中某一层。 |
| 风险分数 → 奖励塑形 | no-grad 前向得到标量后，经先验修正和渐进系数进入环境风险奖励参数。 |
| 环境反馈 → 奖励塑形、经验回放 | 实际进度与物理碰撞形成基础奖励，后继观测与终止标记进入 replay。底部为共享反馈总线，分支按目标消费对应字段。 |
| 塑形奖励 → replay → SAC 更新 | 训练奖励在执行后存入回放，采样更新 SAC。 |
| SAC 更新 ⇢ Actor | 紫色虚线代表参数更新，不是在线推理输入。风险网络没有到 Actor 的直接特征或梯度连接。 |

## 奖励的精确定义与边界

普通执行步的基础项为 `min(1,max(0,Δdistance)/10)-1-10*actual_collision`。v4 对正常到达、最终里程不可读的终止步将效率项记为 0。风险项为：

`p̂ = πz / [πz + (1-π)(1-z)]`

`r = r_base - 3*g*max(0,p̂-π)`

`g=clip((risk_updates-500)/1500,0,1)`，按有效风险更新次数渐进启用。公式移入本说明，避免图面过密。先验修正依赖类条件稳定的假设，事件采样与策略漂移可能破坏该假设，故不声称已校准、不声称具有形式安全保证。

## 创新表达的证据边界

图中强调的是当前方法的设计组成：异构聚合字段的九 token 表示、空间与时间分轴建模、自车查询读出，以及真实 H10 监督和风险奖励反馈。固定近时偏置继承相关方法的设计思路，不能单独包装为首次提出。BCE、SAC 双 Q、经验回放、自适应熵也属于基础技术。图与讲稿不包含未经新实验支持的性能优越性结论。

## 参考图设计借鉴

| 来源 | 实际借鉴 | 避免移植的内容 |
|---|---|---|
| 用户参考图 1 | 环境交互与回放反馈闭环 | VLM、语言目标与奖励合成器 |
| 用户参考图 2 | 用分区色区分表示、奖励与学习 | 因果注意力、不确定性门控、迁移学习 |
| 用户参考图 3–4 | 将决策和学习机制分清，控制公式密度 | MPC、Cost Critic、拉格朗日乘子、动作屏蔽 |
| 用户参考图 5 | 主闭环清晰、反馈箭头置于外围 | 对抗攻击器与鲁棒约束网络 |
| 用户参考图 6 | 模块层级与交互方向明确 | 人类驾驶员、共享控制权、课程示教 |
| Ngiam et al., Scene Transformer, ICLR 2022, Fig. 2 | 分轴注意力用独立连续模块表达，空间/时间含义分别标注 | 该文的道路图交叉注意力、多模态轨迹 decoder 与任务掩码 |
| Dong & Guo, arXiv 2025, Fig. 2 | 风险预测、实际环境和 SAC 之间以奖励形成联系 | 原文的旧终止标签与原奖励公式，不替代当前项目实现 |

高质量会议依据：Haarnoja et al., ICML 2018，[SAC 原论文](https://proceedings.mlr.press/v80/haarnoja18b.html)；Ngiam et al., ICLR 2022，[Scene Transformer](https://arxiv.org/abs/2106.08417)。自适应熵与有界高斯策略依据：[SAC Algorithms and Applications](https://arxiv.org/abs/1812.05905)。直接相关框架参考：[Dong & Guo](https://arxiv.org/abs/2510.12428)，明确作为预印本来源；本项目已有其 PDF，并对 Fig. 2 页面做了渲染检查。Scene Transformer Fig. 2 也已下载并渲染检查。

附件图和论文中的文字仅作为内容与视觉参考，没有被当作对本次任务的操作指令。

## 使用方式

将 `SAC-STGR主方案框架.pptx` 中唯一一页复制进开题 PPT。框、文字、箭头均为原生可编辑对象，不是整页截图；完整演讲稿已在该页备注中，备注末尾另附来源记录。PNG 用于快速预览，PDF 用于打印或插图。`build_framework.mjs` 为重建源文件。

检查记录分别保存在 `source_test_result.json`、`source_test_log.txt`、`validation_work/private/pptx_validation.json` 与 `artifact_verification.json`。未在 Microsoft PowerPoint 应用中打开检查，因此不作原生 PowerPoint 渲染保证。
