"""Generate the analysis text strictly from derived seed observations."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
O=Path(__file__).resolve().parents[1]
D=O/'data'
tr=pd.read_csv(D/'training_per_seed.csv');te=pd.read_csv(D/'test_per_seed.csv');cu=pd.read_csv(D/'test_cumulative_per_seed.csv')
fa=pd.read_csv(D/'test_final_mean_std.csv');imp=pd.read_csv(D/'relative_improvements.csv')
names=dict(m1='M1',fcfs='FCFS',ppo='PPO',wang='Wang')
labels=dict(aql='AQL（辆/组）',awt='AWT（s）',reference_cr_percent='CR（%）',mean_speed='平均速度（m/s）',arrived='完成车辆数（辆）',successful_arrivals='无碰撞完成数（辆）',collision_pair_events='碰撞对事件（次）',collision_events_per_1000_departed='每千出发车辆碰撞对事件',collision_vehicle_fraction='曾碰撞车辆比例',completion_fraction='无碰撞完成比例')
metrics=['aql','awt','reference_cr_percent','mean_speed','arrived']
def val(m,k):return fa[(fa.method==m)&(fa.metric==k)].iloc[0]
def fmt(m,k):
 r=val(m,k);return f"{r['mean']:.4f} ± {r['std']:.4f}"
def change(m,k):return imp[(imp.baseline==m)&(imp.metric==k)].relative_improvement_percent.item()
def mdtable(cols,rows):return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(str(x) for x in r)+' |' for r in rows])
main=(O/'tables/main_results.md').read_text(encoding='utf-8')
safety=(O/'tables/safety_audit.md').read_text(encoding='utf-8')
rel=(O/'tables/relative_improvements.md').read_text(encoding='utf-8')
report='''# 四方案三随机种子实验结果与分析

## 数据范围与可比性

本分析使用 `experiments/joint-20261208T141950408833973` 的 M1、FCFS、PPO 与 `experiments/wang-common-200-v1` 的 Wang 全部已有三种子结果（11、23、37）。M1、PPO、Wang 各200 Epoch，每 Epoch 1000次决策，共200000次决策；FCFS无需训练。每方案3次冻结测试，每次1000 Simulation Steps；步长1 s。测试用共同 nominal 流量、相同网络和同号随机种子，两个实验集的训练与测试场景 ID 一致。最终预算模型固定，没有按测试表现择优。共9次训练和12次测试，训练物理指标逐条重算，测试逐步重算，并与原结果核对。

每个学习方案的训练种子和测试仿真种子按同号配对，当前并非3×3模型与场景的完全交叉实验。统计单位是一次独立种子运行，学习方案的跨种子离散混合训练及仿真随机性；FCFS仅有仿真随机性。相同随机种子并不意味着策略改变后依然有相同的状态访问或随机数消耗。独立性是按运行设计而非把连续时间点或车辆当作重复样本；共同流量文件、单一场景限制了外推。

Wang 明确指“共同执行器下的作者代码适配方案”：采用Rainbow DQN（C51、dueling、double-Q、优先回放等），96维/100 m观测及Stop/Go请求，保留flexible占用冲突屏蔽，将动作接入共同±3 m/s²执行限制和共享Env。M1/PPO使用98维观测和连续加速度。Wang安全机制和观测不同，故本比较评价整个实现方案，不能等同于未经适配的原论文复现，更不能把差异完全归因于某种强化学习优化器。

三方案的Epoch均按决策预算计数，实际仿真步数、车辆动作数和更新次数不同；Wang在无受控车辆时仍推进仿真，reset亦包含物理步。训练完成数保留原始计数分面，并提供每千实际仿真步完成率；其余训练物理平均指标定义一致，可同图比较，但访问状态与物理时域仍不同。Total Reward按实际训练目标分面：M1含风险塑形，PPO无此项，Wang优化作者冲突/等待奖励。奖励绝对高低不可作为跨方案综合性能排名。

Wang仅记录author_reward_sum和physical_reward_sum，后者含碰撞惩罚，不是Efficiency Reward；本次不对未记录的效率分项反推估计。Efficiency Reward仅展示M1/PPO，Risk Model Loss仅展示M1；FCFS无训练曲线。所有缺失和不适用项保留缺失，不填0。

实际优化器参数、风险启用门控及实测仿真/车辆样本预算另见[配置与预算审计](configuration_audit.md)。

## 指标定义、单位与统计规则

令T为实际观察步数，G=32为四路口的方向组数，n_(g,t)为组g在30 m控制区内的车辆数，w_(g,t)为组内车辆等待量的均值（空组为0），V_t为全网在场车辆，v_(i,t)为其速度，C_t为Env当步参考冲突车辆计数，E_t为进入内部车道计数，A_t、D_t为当步到达和出发ID集合。

- AQL = Σ_tΣ_g n_(g,t)/(G·T)，单位辆/组；源码不施加停车速度阈值，因此更准确地说是控制区车辆占用量，不能解释为纯停车队长。
- AWT = Σ_tΣ_g w_(g,t)/(G·T)，单位s；先组内平均，再组和时间平均，包含空组0值。不是完成车辆的行程延误，也不是所有车辆等权平均等待时间。
- CR = 100·Σ_t C_t/Σ_t E_t，单位%。C_t来自仍可查询、位于指定路口内部的碰撞车辆集合；这是参考比率，不是独立碰撞对事件率、单车事故概率或保证在0–100%内的概率。分母为0时无定义。
- 平均速度 = Σ_tΣ_(i∈V_t) v_(i,t)/Σ_t|V_t|，单位m/s，是车辆时间样本加权平均，不能简单平均各步速度均值。
- 完成车辆数 = |∪_t A_t|，单位辆，累计去重计数；不排除曾碰撞者。补充无碰撞完成数 = |(∪A_t)\\(∪collided_t)|，无碰撞完成比例以累计出发数为分母。碰撞对事件仅计连续出现同一碰撞对的起点，离开后再次出现可形成新事件；这与CR口径不同。
- 共同效率奖励 r_eff=min(1,max(0,Δdistance)/10)−1；v4对已到达且缺失最后里程的车辆将progress置10，终端效率项为0。物理总奖励=r_eff−3·risk−10·collision。M1的风险项来自训练期风险模型，PPO无风险项；Epoch奖励是实际车辆动作奖励的和，补充每车辆动作效率均值避免样本数量影响。
- Risk Model Loss为M1每Epoch实际风险更新的平均BCE，再跨种子聚合；无更新的Epoch缺失。不是风险预测测试集损失。首Epoch没有有效风险更新时保持缺失；窗口描述统计仅平均实际存在更新的Epoch，data中保留有效Epoch数。

每个种子先用完整测试1000步求一个最终指标x_s；表中 μ=(Σ_s x_s)/3，SD=sqrt[Σ_s(x_s−μ)²/(3−1)]。累计计数取最终端点，累计比率使用原始分子分母，不平均时间曲线，也不将三种子分母汇总后求比率。测试曲线的AQL/AWT/CR/速度均为从第1步到当前步的累计统计，完成数为累计计数；这是与主表一致的过程展示，并非瞬时交通状态。训练则每个Epoch单独统计。

所有均值线均为实线，阴影为均值±样本SD（ddof=1），不是置信区间；仅在三个种子都有效时绘制，不插值、不平滑、不补值、不截断负向SD带。数学上的均值−SD可小于0，不代表观测出现负值。统一色盲友好配色与Times New Roman，PNG为600 DPI、PDF嵌入矢量文字字体。CR保留全部早期峰值，同时给出后段局部放大。

## 完整冻结测试与改善幅度

'''+main+'''
最优均值按原始未四舍五入数据加粗；AQL/AWT/CR越低越好，速度/完成数越高越好。三线表的真实排版见同名PNG/PDF和booktabs LaTeX；Markdown用于方便检索。

'''+rel+'''
改善幅度采用组均值之比：越低越好的指标为100·(基准均值−M1均值)/|基准均值|，越高越好则为100·(M1均值−基准均值)/|基准均值|。正数表示改善，负数表示退化；它不是各个种子百分比改善的均值。分母为0时输出N/A并保留绝对差，不输出无限大；本次四方案主指标的组均值基准均非0，逐种子安全计数有0，不能由此计算该种子的有限相对下降率。

'''
for m in ['fcfs','ppo','wang']:
 report+=f"相对{names[m]}，M1的五项改善依次为AQL {change(m,'aql'):+.2f}%、AWT {change(m,'awt'):+.2f}%、CR {change(m,'reference_cr_percent'):+.2f}%、速度 {change(m,'mean_speed'):+.2f}%、完成数 {change(m,'arrived'):+.2f}%。"
 a=val('m1','reference_cr_percent')['mean'];z=val(m,'reference_cr_percent')['mean']
 report+=f" CR绝对差为{a-z:+.6f}个百分点；完成数绝对差为{val('m1','arrived')['mean']-val(m,'arrived')['mean']:+.2f}辆。\n\n"
report+='''M1相对PPO的均值优势不能解释为逐种子、全时间持续占优。下面完整列出五项主指标在同号种子的优劣，平局按原始值判断。

'''
rows=[]
for m in ['fcfs','ppo','wang']:
 for seed in [11,23,37]:
  a=te[(te.method=='m1')&(te.seed==seed)].iloc[0];z=te[(te.method==m)&(te.seed==seed)].iloc[0]
  better=[];worse=[];equal=[]
  for k in metrics:
   d=(z[k]-a[k]) if k in ['aql','awt','reference_cr_percent'] else (a[k]-z[k])
   (equal if abs(d)<1e-12 else better if d>0 else worse).append(labels[k])
  rows.append([names[m],seed,'、'.join(better) or '无','、'.join(worse) or '无','、'.join(equal) or '无'])
report+=mdtable(['基准','种子','M1较优','M1较差','相同'],rows)+'\n\n'
report+='测试重复性也有差异：'
for k in ['reference_cr_percent','awt','mean_speed','arrived']:
 a=val('m1',k)['std'];z=val('ppo',k)['std']
 report+=f'{labels[k]}的M1样本SD比PPO低{100*(z-a)/z:.2f}%；'
report+='但仅3个重复不足以稳健估计总体方差，CR相对离散仍较大，不能将较小SD解释为可靠安全保证。\n\n'
report+='''## 安全审计与运行效率权衡

'''+safety+'\n\n'
for m in names:
 r=te[te.method==m]
 report+=f"{names[m]}的出发数范围为{r.departed.min():.0f}–{r.departed.max():.0f}辆；最终完成{fmt(m,'arrived')}辆，无碰撞完成{fmt(m,'successful_arrivals')}辆，物理碰撞对事件{fmt(m,'collision_pair_events')}次。\n\n"
report+='''M1并未在所有目标上支配各方案。FCFS及Wang的低碰撞伴随更低通行速度或更高等待；参考CR的分母随控制策略和路口进入量变化，应与物理碰撞事件、碰撞车辆比例、无碰撞完成数一起看。低CR不能单独证明绝对安全，增加到达量也不能自动等同于安全完成。固定1000 s测试存在未完成车辆截尾，不能将这些指标替代完整行程时间或长期稳态吞吐。

FCFS按首次进入控制区时刻排序，检查连接级冲突和路口占用，并为当前批次获准方向预留通行；Wang的Go请求在flexible机制检测到占用冲突时会被覆盖为减速。这些实现与低碰撞、等待积累的观测相容。M1采用连续控制和训练期风险惩罚，冻结测试只运行确定性actor，没有测试时风险过滤或硬预约。上述是源码与结果一致的可能解释，缺乏关闭保护机制、无风险SAC等受控消融，不能当作单一模块因果证明。

## 测试过程与时间位置

以下检查点均来自原始每一步轨迹，不是挑选有利阶段。累计统计天然具有随时间平滑和早期小分母敏感的特点，阴影收窄不能直接解释为策略瞬时稳定性提高。

'''
rows=[]
for t in [250,500,750,1000]:
 for m in names:
  g=cu[(cu.method==m)&(cu.simulation_steps==t)]
  rows.append([t,names[m]]+[f'{g[k].mean():.4f} ± {g[k].std(ddof=1):.4f}' for k in metrics])
report+=mdtable(['Steps','Method']+[labels[k] for k in metrics],rows)+'\n\n'
report+='''M1与PPO在前250步的多项累计统计相近，但500和750步的M1累计CR反而更高，直到终点才低于PPO。因此不能以最终均值断言M1在整个测试期间始终更安全。完整曲线保留所有早期峰值及后期变化；其余方案同样以完整曲线和四个固定检查点评价。

## 训练动态、收敛速度与稳定性

训练的首20与末20 Epoch在本次分析中统一采用描述窗口（1–20、181–200），每个种子先求窗口均值，再跨三种子求均值和SD。表中的早晚差异描述学习过程，不构成收敛检验，也不能按曲线首次越过某阈值作事后择优。每个Epoch的实际时域不同，无法仅用Epoch轴评价等物理暴露、等计算资源的收敛速度。

'''
rows=[]
for m in ['m1','ppo','wang']:
 for k in ['reference_cr_percent','aql','awt','mean_speed','arrived','reward_sum','efficiency_reward_mean','risk_loss']:
  g=tr[tr.method==m]
  if not g[k].notna().any():continue
  cells=[]
  for lo,hi in [(1,20),(181,200)]:
   w=g[g.epoch.between(lo,hi)].groupby('seed')[k]
   a=w.mean(); sd=w.std(ddof=1)
   cells.append(f'{a.mean():.4f} ± {a.std(ddof=1):.4f}')
   cells.append(f'{sd.mean():.4f}')
  rows.append([names[m],labels.get(k,k),*cells])
report+=mdtable(['Method','Metric','Early seed means ± SD','Early within-seed epoch SD (mean)','Late seed means ± SD','Late within-seed epoch SD (mean)'],rows)+'\n\n'
report+='''M1的首20到末20 Epoch每动作效率奖励由−0.0863升至−0.0521，但PPO起点更高（−0.0725），末段为−0.0539；不能据此声称M1的效率学习速度全面更快。M1末段BCE为0.2546，较初段0.4055下降约37.2%，窗口内Epoch波动由0.1175降至0.0057，这支持训练优化趋于稳定的描述。可是M1训练CR由0.0460%升至0.0514%，末段也高于PPO的0.0416%；风险损失与训练交通安全没有一致单调关系，这一不利事实不能忽略。

Wang首末窗口AWT从0.0970 s降至0.0412 s，作者奖励由−417.09升至−40.21，但末段CR仍为0.0768%，高于M1/PPO。曲线存在局部等待与速度尖峰；其稳定的后期训练均值也未避免测试AWT达23.7021 s、速度降至4.8080 m/s。训练与测试流量文件不同、负荷过程不同，保守冲突机制在测试中的等待积累是与源码相容的解释，现有对比不足以确定具体原因或证明泛化失败的唯一来源。

跨种子阴影描述同一Epoch不同运行之间的离散，窗口内Epoch SD则反映单次运行时间波动，二者不可互换。全部中间窗口也导出到training_window_diagnostics.csv，保留不利波动。Total Reward受训练目标、样本数与状态分布共同影响；M1风险惩罚逐步启用会使奖励趋势与纯效率不同。效率分项更接近共同目标，但还应结合每动作均值与实际交通指标。即使末20 Epoch曲线较平，也只支持在当前预算末段变化有限，不能证明达到最优或收敛到同一策略。

训练耗时仅记录已有运行元数据，硬件、更新口径与恢复次数没有统一校准，故不作等算力速度排名。Wang的elapsed_this_attempt_seconds仅本次执行尝试时间，不能无条件当完整训练总成本。测试与训练场景不同，良好的训练平均指标不能直接保证冻结测试性能。

## 风险预测效果与证据边界

M1风险网络含空间注意力、时间编码与近因偏置，并以正负平衡真实标签批次训练；自然碰撞阳性率远低于50%。Risk Model Loss下降只能说明在所抽取训练批次上BCE优化，不能独立证明泛化、校准或安全控制改善。以下使用已有prequential诊断：预测先产生，标签延迟解析，最终仅保留最近10000个已解析预测；不是固定独立测试集，窗口相互重叠、车辆轨迹相关。

'''
rows=[]
summ=json.loads((D/'training_run_summary.json').read_text())
for r in summ:
 if r['method']!='m1':continue
 q=r['risk_prequential'];p=q['positives']/q['resolved'];prior=p*(1-p)
 rows.append([r['seed'],q['resolved'],int(q['positives']),f'{100*p:.3f}',f"{q['brier']:.6f}",f'{prior:.6f}',f"{100*(prior-q['brier'])/prior:+.2f}",f"{q['log_loss']:.6f}",f"{100*q['balanced_score_recall']:.2f}",f"{100*q['balanced_score_false_alarm']:.2f}"])
report+=mdtable(['Seed','Resolved','Positive','Prevalence (%)','Brier','Constant prevalence Brier','Brier improvement (%)','Log loss','Recall (%)','False alarm (%)'],rows)+'\n\n'
report+='''Brier和log-loss采用先验校正后的概率估计，而召回率与误报率采用平衡训练原始score≥0.5，不能混作同一个概率阈值。常数Brier=p(1−p)使用该窗口已知阳性率，是事后描述参照，不能当作另一个部署预测器。种子23的模型Brier比该参照更差，应与另外两种子的改善并列报告。极低阳性率可使小绝对Brier看起来很好，约9%的负例误报也可能给效率带来塑形压力，但现有数据无法隔离其最终影响。

冻结测试关闭风险模型，风险预测效果只能由训练期在线诊断作有限评价；缺少独立风险测试、PR-AUC、完整校准曲线、风险消融和多流量泛化。M1对PPO的比较同时改变了SAC/PPO优化方式及风险塑形，不能独立证明Transformer或近因偏置的贡献。

## 综合判断与改进方向

在当前三次配对运行、nominal流量和固定1000 s测试下，M1相对PPO的五项主指标均值较优，但部分效率差异很小且存在不利种子和不利中间阶段；相对规则或受保护方案，效率收益伴随更高碰撞。没有预设安全约束、综合效用权重或可接受风险阈值，无法给出客观单一综合排名，更不能宣称M1全面最佳。

后续可在独立任务中增加随机种子与训练×测试场景交叉设计，纳入更长测试、不同流量及完整行程延误；通过无风险SAC、相同保护机制、相同观测/动作预算的消融识别机制贡献；在独立自然分布风险集上评估PR-AUC、召回/误报权衡和校准；比较训练风险塑形与测试时可审计安全约束的效率成本。这些是改进建议，本次没有运行任何新训练或测试。

本次仅作描述性统计，未执行显著性检验，不宣称统计显著。n=3不足以稳健确认总体差异或小概率安全保证。标准差也不是总体置信区间。输入和计算均可由data/source_manifest.json、CSV及scripts追踪，全部新增文件位于本分析目录，原始数据及references未作写入。

## 实现证据索引

- 指标观察、累计与比率：src/sac_rwb/algos/p5_metrics.py:15–112；组车辆/等待与冲突：Env.py:204–221、479–481、673–698。
- 物理奖励和分解：Env.py:898–918；core/physical_reward.py:4–8；scripts/reward_logging.py。
- M1风险网络与采样/诊断：algos/original_models.py、joint_risk.py:18–86、risk_optimization.py；冻结测试关闭预测：scripts/p5_worker.py:321–349。
- SAC/PPO/FCFS：sac/SAC.py、algos/system_baselines.py，FCFS:482–519。
- Wang适配与奖励：algos/mixed_author/adapter.py:144–194、env_adapter.py:46–80、controller.py:20–41、reward.py:5–15、learner.py:14–29、90–107、observation.py:24–61。
'''
(O/'analysis.md').write_text(report,encoding='utf-8')
print('Report written:',len(report),'characters')
