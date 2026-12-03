# 当前P5执行协议

当前任务仅M1和S0，profile为m1-s0-paired-v1，参数正本[p5/m1_s0_paired.json](p5/m1_s0_paired.json)，入口`scripts/run_m1_s0_paired.py`。算法risk-balanced-20261203、共同基础奖励source-reward-v1、评价reference-cr-v1均不变。

两组共用11、23、37三个种子，每种子训练300 Episode×1000决策步=300000步。每个模型仅使用对应同号随机种子测试一次1500仿真步，共6次训练及6次测试；训练/测试路线分开，不是3×3交叉矩阵。固定最终预算checkpoint，不按测试挑模型。

训练记录AQL、AWT、CR、Total Reward、Efficiency Reward和真实发生的Risk Model Loss；S0不建风险训练池、不补零。模型/日志按方案、种子、独立运行目录分开；已有输出拒绝覆盖。训练失败或无成功退出记录时不测试其模型。

测试原始physical.jsonl.gz覆盖1500步，test-curves.csv为1500行累计曲线，result.json含最终计数、分母与检查点哈希。AQL单位veh，AWT单位s，CR为累计路口碰撞车辆观察数/累计路口进入次数×100%，分母为零时留空。每个种子一份完整测试统计，再求三个种子的均值和样本标准差（ddof=1），不把相邻仿真步当独立重复，不自动宣称统计显著性。

旧P5运行、模型、TensorBoard、可视化和独立结果分析已清理。P0–P4、references及必要源码/配置保留。历史单种子与七组协议只作兼容，不用于本次任务。完整命令与目录见[P5说明](p5/README.md)。
