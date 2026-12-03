# 写作记录

2026-11-12：精简稿 3.1–3.3 以当前时空 Transformer 方法为主线，避免叙述来源和替换过程。3.4 按用户最新明确要求保持原文，故其中既有文献和消融内容仍在；这一限制须在后续稿件整合时单独处理。

## 2026-12-03 既有结果分析口径

最新分析入口为results/m1_s0_analysis/report.md；当前seed11训练与测试结果替代旧进度中“无结果”的时间状态，不修改历史审计。AQL=30m范围组均车辆数，AWT=组×步平均等待时间，CR=reference_conflicts/intersection_entries。M1冻结测试效率改善、安全性退化同时报告；风险loss下降不是碰撞改善证据。完整规格、独立复核与能力审计见results/m1_s0_analysis/review.md。无新增训练或测试。

## 2026-12-03 原文核查与新风险训练修订

默认修订risk-balanced-20261203，参数正本为plan/p5/protocol_optimized.json与m1_s0_optimized.json；旧参数和既有run/results保留。指标schema不变；论文与公开源码差异、正例遗忘/弱风险塑形/RNG耦合证据、消融映射、实际代码变更、215项完整回归与8项最新专项及SSH命令统一见plan/review/m1-optimization-20261203.md。新修订尚无真实交通性能结论，不混用旧weighted loss与新balanced BCE。

## 2026-12-03当前P5命令口径

仅M1/S0×共同11/23/37三种子，300Episode×1000决策步，训练/测试种子一一对应，测试1500仿真步。使用scripts/run_m1_s0_paired.py与plan/p5/m1_s0_paired.json；all自动训练测试、train/test可分开。旧P5结果及分析已按本次授权清理，不再将其路径作为可用结果入口。主代码与旧兼容配置保留；无需使用历史100Epoch单种子或3×3测试矩阵命令。
