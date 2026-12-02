# 指标与源码对齐任务包

- Scope: 核查原始PDF/作者源码、真实M1/S0结果，修复指标、奖励日志、源奖励基线和M1消融一致性。
- Inputs: references/ 全部作者源码和PDF；plan/p5/runs/ 中 seed11/3000 的真实产物；当前 src/ scripts/ tests/。
- Allowed edits: 当前源码、脚本、配置、测试、plan/review 与进度；历史运行与 references 只读。
- Deliverables: 证据核查报告、版本隔离、日志与曲线脚本、功能验证、服务器执行命令。
- Rejection checks: 不用虚构零风险损失；不把训练图冒充测试；不把历史碰撞车辆比率改名为原文CR；不声称优化已经优胜；所有组共享基础奖励与训练预算。
- Verification: 单元回归、静态口径/参数检查、真实历史日志重算、合成环境冻结评价与曲线终点检查。
- Stage: S1/S3/S5 工程核查，不撰写或改写论文章节。
