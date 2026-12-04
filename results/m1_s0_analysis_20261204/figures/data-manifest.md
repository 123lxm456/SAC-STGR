# 图表数据清单

所有数据均为真实实验数据。唯一run：`plan/p5/runs/m1-s0-300ep-20261203T090407826661977`；训练/测试种子11、23、37，各方法3个训练模型与3次配对测试。禁止混用旧版本。

| 图 | 数据 | 统计与图层 | 脚本 | 输出 |
|---|---|---|---|---|
| training_overview / training_* | data/training_epochs.csv | 各种子先做10Epoch尾随均值，再计算种子均值±样本SD；浅细线为未平滑种子均值 | analyze.py | figures/*.png/svg/pdf |
| test_overview / test_* | data/test_cumulative.csv | 每仿真步累计值的种子均值±样本SD，不平滑 | analyze.py | figures/*.png/svg/pdf |
| training_all_seeds_raw | data/training_epochs.csv | 300Epoch全部原始点，按种子配对 | analyze.py | figures/*.png/svg/pdf |
| test_all_seeds_raw | data/test_cumulative.csv | 1500步累计指标，按种子配对 | analyze.py | figures/*.png/svg/pdf |
| training_normalized_reward | data/training_epochs.csv | 每回合总奖励/车辆动作样本数，10Epoch尾随均值 | analyze.py | figures/*.png/svg/pdf |

M1蓝实线#0077BB，S0橙虚线#EE7733；DejaVu Serif；PNG450DPI，SVG/PDF矢量。阴影为种子间±1样本SD，不是置信区间，可能跨过物理边界，图不截断阴影。10Epoch窗口不足时无平滑粗线；缺失风险更新Epoch不插值不补零。测试CR分母为0时留空；总体曲线须3种子均有定义时才画均值，避免静默改变样本数。原始逐种子图展示所有可用点。

来源逐文件SHA256与大小见data/source_manifest.json；原始曲线跨种子聚合值见data/curve_mean_sd_raw.csv。六训练指标含S0实际不存在的risk loss，仅画M1。

补充：test_nonoverlapping_blocks由test_stages.py从累计分子分母作差重建真实非重叠区间；误差棒为种子间样本SD。test_cr_detail由cr_detail.py展示完整CR及300步后的局部细节，数据均来自data/test_cumulative.csv，不丢弃全程图。两图均导出PNG/SVG/PDF。
