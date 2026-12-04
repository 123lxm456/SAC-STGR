# 使用与复现

阅读 report.md。图表位于figures/，每图提供450DPI PNG、SVG、PDF；data/保留全部种子与缺失值；tables/含测试汇总、训练窗口、测试检查点及非重叠区间。

在工作区根目录用现有Python（numpy/pandas/matplotlib）离线运行：

```powershell
python -B results/m1_s0_analysis_20261204/analyze.py
python -B results/m1_s0_analysis_20261204/test_stages.py
python -B results/m1_s0_analysis_20261204/verify.py
```

analyze.py对1800份训练回合物理日志复算指标，并核对回合奖励、风险loss端点和六次测试的全部累计数据。test_stages.py重建非重叠区间并绘图。verify.py独立核对来源哈希、输出行数、主表统计、缺失值、图像DPI、SVG/PDF与报告图片链接。不会训练、仿真测试或写入源实验目录。为复现最终的CR细节图，另运行cr_detail.py。

当前实际环境为已有Anaconda Python3.13.9、numpy2.3.5、pandas2.3.3、matplotlib3.10.6；未创建research环境或安装依赖，避免为可完成的绘图改变环境。

图表/表格口径见figures/data-manifest.md、tables/table-schema.md。结果说明见verification.json、quality_verification.json、review.md。inspect_training.py是保留的早期只读统计检查脚本，不是训练代码。
