# 图表数据清单

| 图组 | 数据 | 类型 | 来源 | 脚本 | 输出 |
|---|---|---|---|---|---|
| train_*与training_comparable_overview | data/training_per_seed.csv; data/training_mean_std.csv | 真实 | 当前6份训练、1200个epoch物理日志与reward文件、training.jsonl | analyze.py | figures/*.png与*.pdf |
| test_* | data/test_cumulative_per_seed.csv; data/test_cumulative_mean_std.csv | 真实 | 当前9份完整physical日志 | analyze.py | figures/*.png与*.pdf |

来源哈希详见data/source_manifest.json。曲线不平滑、不插值，阴影为三种子的±1样本SD（非置信区间）；不足三个有效种子的点不绘制。BCE以每种子每epoch实测更新loss均值为观察值，先epoch内再跨种子。总奖励目标不同而分面；原始训练到达计数因仿真时长不同而分面，并额外提供单位仿真时长到达率。FCFS无训练，PPO与FCFS无风险模型。标准差阴影可能跨越非负指标下界，保留其统计形状而不裁剪。
