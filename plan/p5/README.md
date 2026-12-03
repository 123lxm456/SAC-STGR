# M1 / S0 单种子训练与自动测试

当前任务入口：`scripts/run_m1_s0.py`。参数正本：`plan/p5/m1_s0_single.json`。

- 仅M1、S0；共同随机种子11（训练和测试均使用11），训练/测试路线仍分开生成。
- 每组从头训练100 Episode，每Episode 1,000决策步，总100,000步。
- 每组训练成功后自动加载本组最终actor进行1,000仿真步冻结测试；任一步骤失败即停止，不跳过错误。
- TensorBoard记录AQL、AWT、CR (%)、Total Reward、Efficiency Reward；M1有实际风险更新时记录Risk Model Loss，S0不伪造零值。
- 原始逐步物理日志、分段指标、奖励分量、参数更新记录、协议/场景/权重哈希均保存；测试另自动导出test-curves.csv。
- 单次种子只报告原值，不计算跨种子标准差或声称完成多种子研究矩阵。

在服务器同步本次源码和配置后执行：

```bash
conda activate SAC_RWB
cd ~/Work/LXM/SAC-STGR
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy
python -u -B scripts/run_m1_s0.py --variant both --seed 11 --device cuda --protocol "$PWD/plan/p5/m1_s0_single.json" --output-root "$PWD/plan/p5/runs" --tensorboard-root "$PWD/tensorboard_logs/p5"
```

顺序为M1训练→M1测试→S0训练→S0测试。不需要手动选择模型目录。单独执行某组可将`both`替换成`m1`或`s0`，该组同样自动测试。

每次执行创建新的时间戳目录，打印绝对路径。模型位于`plan/p5/runs/<本次运行>/online/{m1,s0}/11/actor.pth`；M1另保存risk.pth。测试位于同一运行的`closed-loop/{m1,s0}/11/nominal/11/`，含`result.json`、`physical.jsonl.gz`、`rewards.jsonl`及`test-curves.csv`；根目录`summary.json`汇总实际测试指标。

另一个SSH终端或tmux窗口启动TensorBoard：

```bash
conda activate SAC_RWB
cd ~/Work/LXM/SAC-STGR
tensorboard --logdir "$PWD/tensorboard_logs/p5" --host 127.0.0.1 --port 6006
```

原`protocol.json`和`run_experiments.py`保留多种子研究用途，不用于本次单种子/1,000步测试。源码必须与训练时冻结快照一致；中途不要修改源码或协议。

旧P5运行、对应TensorBoard和results/m1_s0_analysis已按本次请求清理，P0–P4与参考文献保留。清理记录：`../review/p5-cleanup-executed-20261202.json`。三份含旧结果的核查/诊断报告经用户补充明确授权已删除，其余审计记录保留。本次未启动真实训练或测试。


## 已完成任务后的续跑（2026-12-03）

早期入口第二次写commands.json使用排他创建，会在M1测试完成后报FileExistsError；现已仅将这个可变索引改为原子更新，共用write_json仍保持排他创建。若已有run遇到该错误，只同步修复后的scripts/run_m1_s0.py，再在同一服务器环境运行：

```bash
python -u -B scripts/run_m1_s0.py --resume "$PWD/plan/p5/runs/20261202T132844658851Z-both-single-11"
```

入口审计已有退出码、结果、模型/协议/物理日志哈希；已完成M1训练与测试不会重跑，缺失的测试曲线CSV会补导出，然后执行S0训练与测试。原plan.json、jobs.json、权重和物理日志保留；原commands.json备份为commands-before-resume-*.json。生成plan-resume-*.json记录本次仅允许入口脚本改变的前后指纹，算法、奖励、指标、worker、协议和场景仍需严格匹配原快照；任何其他源码差异立即拒绝续跑。不要为绕过检查重算所有源码哈希，也不要对已有目录使用清理命令。未完成且已有输出的任务会拒绝覆盖，需另行检查。
