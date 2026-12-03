# 原文核查与M1优化任务包（2026-12-03）

Stage S1/S3/S5。用户授权深入核查并直接优化，先回答指标是否统一；不启动实际训练/测试。保留全部既有结果，reference-cr-v1评价不变；算法新修订必须改变协议哈希并隔离新运行。

资料：references原PDF和SAC-RWB-main只读；tmp/pdfs/dong_guo.txt；当前Env/monitor/p5_metrics/original_models/main_risk/horizon_risk/p5_worker；seed11真实训练测试；results/m1_s0_analysis报告及CSV。

产物：指标核查、消融映射、根因与修改报告；必要实现修复与新版本训练/测试/绘图/协议；功能回归；仅准备冻结计划；完整服务器SSH命令；技能能力审计。

分工：metric_alignment独占scripts/plot_run_metrics.py、scripts/tensorboard_live.py及相关新测试，核查原文/参考实现并补齐指标日志轴与语义；model_review只读诊断时空网络/风险采样/标签/偏置/动作条件及优化建议，不编辑；主控负责风险训练、SAC接口、worker、配置/入口/协议门控/文档与整合验证。不改references或既有run/results。

拒绝条件：削弱S0或不对称公共设置；使用测试结果选参或模型；伪造风险loss/标签；混用旧协议、重写历史日志；无实际交通实验却声称M1性能提升。

验证：指标公式合成可解析检查、缺loss、Epoch映射；风险采样/梯度与mask/偏置；公共SAC行为公平；全回归与静态冻结检查；原始证据哈希回查。CPU合成功能测试不构成交通性能证据。
