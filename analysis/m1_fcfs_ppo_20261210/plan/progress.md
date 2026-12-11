# 进度

2026-12-10：S3实验分析。已锁定用户提供的范围和完整冻结任务矩阵，无需启动新实验。完成指标语义与当前实现审计；主脚本正在重算1200个训练Epoch和9份完整测试。

发现并处理的比较边界：FCFS无训练；PPO无风险模型；M1训练总奖励目标不同；训练Epoch仿真时长不等；参考CR不同于物理事故率；到达不等于无碰撞到达；同号种子3对而非交叉9对；测试风险预测关闭。

独立只读审查由audit_methods完成，实现未见改变当前结果的统计错误；建议增加中间测试时段的实测过程分析及全部曲线聚合复核，已落实到生成与验证脚本。

2026-12-10：S5审查结束。完整分析、18组PNG/PDF和9份派生CSV已生成。最终verify.py退出码0、status=passed：1200个训练Epoch、9份1000步测试、全部绘图点均值和SD、端点与原汇总一致；3631个来源文件内容未变，10个关键实现文件匹配冻结源码SHA256。图像450 dpi、PDF单页结构及嵌入TrueType检查通过；正文9245字符，最终报告与图表哈希保存在verification.json。

## Capability-use audit

- Required/used skills: using-research-writing、paper-orchestration、experiment-results-planning、figures-python、statistical-analysis、writing-core、peer-review、verification；补充阅读environment-setup以确认无需新环境。
- Inputs consumed: 当前冻结plan、6份训练结果与training telemetry、1200个Epoch的metrics/reward/physical、9份完整测试result与physical、现有summary（仅交叉核对）、指标/奖励/风险/FCFS/PPO/SAC当前实现。
- Inputs not used: 历史实验与其他方案不属于本轮冻结矩阵；训练/测试reward全量逐动作journal未另作复制或重放，采用已记录完整Epoch奖励汇总并核对组件恒等式；没有新增消融、独立风险集或外部文献证据。
- Artifacts: analysis.md；tables/results.md；figures/18组450dpi PNG与PDF；data/每种子与聚合表、风险更新诊断、训练窗口、来源清单及verification.json；3份重现脚本；独立任务协议与审查记录。
- Verification run: `python -B analyze.py`完整物理重算；`python -B write_report.py`生成正文表格；图面改进后`python -B analyze.py --plot-only`；最终`python -B verify.py`，退出0。另有AST解析检查、图像目检、子代理独立检查点重算及正文质量审查。
- Spec review: 通过，适用性和口径差异明确保留，未填造FCFS训练或PPO风险loss，全部请求指标已覆盖。
- Quality review: 通过，修正Brier校准解释与反转时刻措辞；保留所有不利阶段及种子。
- Remaining risk: 3种子与单一流量、测试截尾、缺少消融与独立预测集；不作显著性或机制因果优越性宣称。
