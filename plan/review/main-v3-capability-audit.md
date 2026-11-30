# M3任务能力使用审计

任务以实现优化、证据诊断和技术规范同步为主，不是新论文或整章起草。使用using-research-writing路由、experiment-results-planning、verification及writing-core约束数据边界与方法表述；没有请求或使用子代理。读取documents技能用于判断旧Word导出处理边界，本轮没有生成或编辑Word内容，仅将两份原导出改为historical文件名，避免把旧模型公式当现行版本。

消费资料：旧analysis_summary.json、seed_equal_density_means.csv、offline_metrics.csv、test_runs.csv表头及report_sections.json；相关源码包括Env、SAC、P4/P5训练、缓冲、风险模型及物理指标；当前README、技术规范与章节。旧证据摘要和哈希在main-v3-baseline.json，原始旧报告/实验已按用户要求清理，不能再声称可从本地完整重算旧实验。没有读取或更改reference内容用于生成本轮方案，仅以只读方式计算文件哈希确认保护。

外部理论核验采用PyTorch TransformerEncoder官方文档、SAC原论文和NeurIPS重要性加权原论文，链接已写入优化分析。没有将论文的一般结论当作本方案性能提升证据。

产物：M3字段规范化及独立时间层初始化、共同自然先验加权训练和风险门控、共同物理进度/碰撞奖励、逐段物理日志及更新记录、自包含运行入口、main-v3协议、现行技术与方法文档、失败诊断和验收记录。

验证命令：python -B scripts/run_unit_checks.py --output plan/review/main-v3-unit-final.json；python -B scripts/verify_plan.py --report plan/review/main-v3-static-delivery.json；python -B scripts/run_candidate.py --variant m3 --seed 41 --prepare-only --output-root plan/review/main-v3-preflight；git diff --check（仅修改的源码与活跃文档）。本机PyTorch2.14.1+cpu；设置MKL_THREADING_LAYER=GNU及OMP_NUM_THREADS=1解决本地OpenMP载入冲突，不使用KMP_DUPLICATE_LIB_OK绕过。目标版本为历史Linux/PyTorch1.13.1+cu117/SUMO1.12.0/RTX4090，尚未复验。

完整回归140项、136通过、4 CUDA跳过，无失败/错误。静态检查包括保护目录原清单、方法文档链接及3.4段落。旧protected-integrity.json中的brief34哈希早于任务前已提交版本；已独立与任务前Git HEAD比较确认本轮未改3.4，使用main-v3-chapter34.json记录这一现存版本基线，未改保护清单或references。旧scope兼容映射已取消，不允许源码哈希替代掩盖修改；旧v2单测改读固定合成协议fixture，算法与数据一致性检查仍保留。

清理自动审查最初拒绝递归清空目录，随后缩窄为已审计979个旧实验文件的逐文件删除，并只删除已空旧目录；没有扩大权限或触碰保护目录。当前reports仅为新实验结果说明，诊断摘要置于plan/review。没有未解决的审批阻塞。

剩余风险：稀有正事件和相关窗口、策略漂移、低先验下风险项弱化、门控不等于验证质量、非平稳奖励回放、归一化可能丢失幅度、较高更新频率带来的算力和过拟合、消失车辆末段进度保守记零、控制区外事件信用分配、未完成目标仿真和多种子评价。独立初始化/特征处理/奖励与调度共同改变，收益不能单独归因于某模块。当前不主张M3性能占优。
