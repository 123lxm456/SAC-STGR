# Reproduction and artifact guide

本目录为独立四方案分析，所有数据来自已有实验；没有运行SUMO、训练或冻结评估。入口：[中文结果与分析](analysis.md)、[主结果三线表](tables/main_results.pdf)、[相对改善](tables/relative_improvements.md)、[实际配置与预算](configuration_audit.md)、[训练总览](figures/training/training_overview.png)、[测试总览](figures/test/test_overview.png)。

## Output layout

- `scripts/analyze.py`: 唯一提取及绘图入口。逐条重算1800个训练Epoch物理日志及12次测试，验证冻结结果，聚合并导出18组图及2组三线表。
- `scripts/baseline_reader.py`: 复制自本项目已有三方案只读分析器，供入口复用其M1/PPO/FCFS提取函数；入口禁用其旧绘图，所有最终图统一由analyze.py重绘。无需直接运行本文件。
- `scripts/write_report.py`: 从真实派生CSV生成中文分析。
- `scripts/verify.py`: 独立复核聚合、端点、样本数、输入SHA256、模型SHA256、600 DPI和PDF嵌入字体。
- `figures/training/`: 8项请求指标单图，另加每动作效率奖励和每千仿真步完成率、总览；共11组PNG/PDF。
- `figures/test/`: 5项请求指标、无碰撞完成数及总览；共7组PNG/PDF。
- `tables/`: 主指标和补充安全指标的真正三线表（600 DPI PNG/矢量PDF/booktabs LaTeX/Markdown），最优均值加粗；相对改善Markdown。
- `data/`: 原始日志派生的种子级数据、三种子聚合CSV、全训练窗口、固定测试检查点、风险更新诊断、输入清单及核验记录。CSV是可复核主数据，未人工编辑。
- `plan/`: 分析协议、方法证据、审查与能力使用记录。

## Commands

从项目根目录，在已安装numpy、pandas、matplotlib、Pillow且拥有Times New Roman字体的Python环境运行：

```powershell
python -B analysis/four_methods_20261214/scripts/analyze.py
python -B analysis/four_methods_20261214/scripts/write_report.py
python -B analysis/four_methods_20261214/scripts/verify.py
```

仅重绘（复用本目录已生成CSV）：

```powershell
python -B analysis/four_methods_20261214/scripts/analyze.py --render-only
```

版本见`data/environment.json`。Windows实际使用`C:/Windows/Fonts/times.ttf`，字体文件哈希见`data/font.json`。其他系统需安装有授权的Times New Roman，找不到字体时脚本会明确失败，不静默替换字体。`-B`避免给源码目录新增pycache。脚本仅导入指标和日志读取模块，不导入SUMO控制入口，不载入执行模型。

## Statistical/plot contract

种子11/23/37为基本观察单位。所有线均为三个有效种子的算术均值；阴影为±样本SD（ddof=1），不是置信区间。无平滑、无插值、不填0、不裁剪SD带；不足三个有效值时不画均值/SD。测试AQL/AWT/CR/速度采用从1到当前步的累计加权统计，完成数为累计去重计数，主表取1000步端点。训练每Epoch独立统计。

FCFS无训练；Wang未记录独立效率奖励分项；PPO/FCFS/Wang无M1风险模型，均不伪造相应曲线。总奖励按不同训练目标分面，训练完成数因实际时域不同分面，并补充按仿真步归一化的图。定义、公式、适配差异及限制见analysis.md。

`data/source_manifest.json`给出4884份已消费原始文件及代码/配置的路径、字节数和SHA256，`data/verification.json`记录重新核验；没有读取或写入references。原始日志在提取后再次逐文件校验哈希。`data/extraction.log`含三方案读取器的中间输出，最终四方案结果以本目录最终CSV、表及verification为准。

PDF均为矢量绘图，TrueType字体嵌入；PNG写入600 DPI元数据。用于目检的`data/qa_contact_sheet.png`为缩小预览，不是交付高清图。LaTeX表使用booktabs宏包，原始表格精度四位小数，不以舍入后数值判断最优。
