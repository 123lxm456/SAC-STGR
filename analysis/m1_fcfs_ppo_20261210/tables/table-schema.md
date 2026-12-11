# 表格口径

test_per_seed.csv：9行完整测试统计，保留每个种子计数与分母。

test_final_mean_std.csv：先每种子完整聚合，再方法内三种子等权，mean与sample SD(ddof=1)。字段n=3。相对改善：越小越优为100×(baseline−M1)/|baseline|，越大越优为100×(M1−baseline)/|baseline|。负值代表退化，基线为0时不计算相对值。CR绝对差以百分点解释。

training_window_diagnostics.csv：先种子内对固定epoch窗口求均值和epoch间SD，跨种子汇总用于描述演化，非收敛检验。risk_prequential_updates.csv是重叠滑窗诊断，不能将行数当独立样本量。
