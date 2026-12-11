# Task packet

- Scope: 8项训练指标、5项测试指标、跨种子汇总与真实结果分析。
- Inputs: frozen plan/jobs, 6份训练结果及1200个epoch原始物理日志、9份完整测试物理日志、当前实现。
- Allowed edits: 仅 analysis/m1_fcfs_ppo_20261210/。
- Required skills: using-research-writing, paper-orchestration, experiment-results-planning, figures-python, statistical-analysis, writing-core, verification。
- Artifacts: PNG/PDF、源数据CSV、统计表、分析文字、可重现脚本、来源哈希清单。
- Rejection checks: 不合并训练与测试；无FCFS伪训练；不补缺失风险loss或未定义CR；不将不同奖励目标横比；不将arrived视为无碰撞完成；不宣称统计显著。
- Validation: 重算全部物理日志；验证测试逻辑及存储SHA256；每个完整种子先统计后求均值和样本SD；最终端点对照；图像与PDF检查；来源文件复核。
- Delegation: 只读子代理 audit_methods 核查实现与指标口径；主代理负责全部新文件和两阶段复核。
