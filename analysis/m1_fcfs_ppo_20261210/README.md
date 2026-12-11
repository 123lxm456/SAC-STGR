# M1 / FCFS / PPO 实验分析

阅读入口：[结果与分析](analysis.md)、[统计表](tables/results.md)、[训练总览](figures/training_comparable_overview.png)、[测试总览](figures/test_overview.png)。所有图均有同名高清PNG（450 dpi）和矢量PDF。

## 目录

| 位置 | 内容 |
|---|---|
| `analysis.md` | 中文实验结果与分析，含公式、口径、相对改善及限制 |
| `figures/` | 18组PNG/PDF，含全部请求指标和必要补充；`data-manifest.md`说明绑定数据 |
| `tables/results.md` | 主指标、补充安全指标、相对改善、训练窗口及测试检查点 |
| `data/` | 每种子及聚合CSV、风险诊断、来源SHA256及验证记录 |
| `plan/` | 本次任务协议与审查记录，独立于原项目计划 |
| `analyze.py` | 只读重算原始物理轨迹、聚合及绘图 |
| `write_report.py` | 从核验CSV生成统计表和中文分析 |
| `verify.py` | 独立校验聚合、端点、图形格式与原始来源未变 |

## 图注与解释

所有线为三种子均值，阴影为±1样本标准差（ddof=1），不代表置信区间；无平滑或插值。固定颜色：M1蓝、FCFS橙、PPO青绿，所有图沿用相同字体、线型、图例和坐标风格。图中文字使用英文以避免中文字体兼容问题，解释与公式见中文分析。

`train_reference_cr_percent`、`train_aql`、`train_awt`、`train_mean_speed`：每种子每Epoch完整物理日志的实测指标。FCFS不训练，不绘制虚构训练曲线。

`train_reward_sum`：方法训练目标不同，使用独立分面，不能用高低评价方法优劣。`train_efficiency_reward_sum`：共同效率项的Epoch总和，但受车辆动作样本数影响；`train_efficiency_reward_mean`补充每车辆动作均值。

`train_risk_loss`：仅M1，先平均每种子每Epoch实际风险更新的BCE，再跨种子聚合；无更新处缺失。PPO/FCFS没有风险模型。

`train_arrived`：每Epoch实测去重到达数，因仿真时长不同而分面；`train_arrivals_per_1000_steps`补充按实际仿真长度归一化的到达率。到达不自动表示无碰撞到达。

`test_aql`、`test_awt`、`test_reference_cr_percent`、`test_mean_speed`：从第1步到当前步的累计统计，与完整测试口径一致。`test_arrived`为累计去重到达数，`test_successful_arrivals`进一步排除曾碰撞者。初始分母为0的点保持缺失。

参考CR图保留完整早期峰值，并内嵌250–1000步的局部放大视图；放大图使用同一真实数据和同一均值±SD，仅调整可视范围，未截除主图任何区间。

`training_comparable_overview`展示6项可对齐指标；`test_overview`展示5项请求指标及无碰撞完成数。总览与单图使用同一CSV。

## 重现

在已安装numpy、pandas、matplotlib、Pillow的Python环境中，从项目目录运行：

```powershell
python -B analysis/m1_fcfs_ppo_20261210/analyze.py
python -B analysis/m1_fcfs_ppo_20261210/write_report.py
python -B analysis/m1_fcfs_ppo_20261210/verify.py
```

只会重写本分析目录的派生文件；不会启动SUMO、训练或测试，也不会修改原始实验。源文件清单位于`data/source_manifest.json`，验证证据位于`data/verification.json`。完整原始实验的哈希核对较耗时。
