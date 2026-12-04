# 表格数据约定

主表：tables/test_summary.csv。AQL单位veh，AWT单位s，reference_cr_percent单位%。每种子仅采用第1500步的完整测试累计结果；方法结果为三个种子的等权均值及样本标准差ddof=1。改善率=(S0均值-M1均值)/S0均值×100%，只对越低越好的指标称改善，负数表示退化。completion_fraction和mean_speed越高越好，应反转该字段的符号解释。

逐种子：data/test_per_seed.csv；六行，seed11/23/37均保留。不把逐步累计数据的均值当最终值，不将9000行当独立样本。

训练窗口：tables/training_windows.csv；每种子每50Epoch各指标均值与回合间样本SD，risk loss Epoch1缺失。正文若报告窗口波动，为三个种子各自窗口SD的算术平均，不与种子间SD混淆。

来源：真实物理日志、奖励回合摘要及训练更新日志。分析不执行仿真或参数更新。
