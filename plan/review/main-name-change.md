# 主方案固定名称

依据用户要求，主方案始终使用M1（代码m1），不因优化迭代改名。main-v3只是实现与实验协议版本。当前入口、配置、结果路径和技术文档已同步；旧审计与已生成配置准备记录保持原样，避免改写历史证据。

为保持对照实现不变，原固定偏置结构在当前协议下使用对照标识a_fixed_bias（A-Fixed-Bias）；当前m1使用MainRiskPredictor。旧协议的m1仍映射旧实现，不将旧权重误认为当前版本；B0和A-B不变。没有修改模型数学结构、奖励、训练预算或评价标准。本轮针对名称与工厂协议分派执行回归，结果见main-name-targeted.log和main-name-worker.log，静态检查见main-name-static.json。references未触碰。
