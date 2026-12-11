"""Build readable tables and a Chinese results chapter from audited CSVs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

O=Path(__file__).resolve().parent
D=O/'data'

def md_table(df):
    return '| '+' | '.join(map(str,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in df.itertuples(index=False,name=None))

def main():
    final=pd.read_csv(D/'test_final_mean_std.csv')
    relative=pd.read_csv(D/'relative_improvements.csv')
    train=pd.read_csv(D/'training_per_seed.csv')
    test=pd.read_csv(D/'test_per_seed.csv')
    curves=pd.read_csv(D/'test_cumulative_mean_std.csv')
    updates=pd.read_csv(D/'risk_prequential_updates.csv')
    runs=json.loads((D/'training_run_summary.json').read_text(encoding='utf-8'))
    names=dict(aql='AQL（辆/组）',awt='AWT（s）',reference_cr_percent='参考CR（%）',mean_speed='平均速度（m/s）',arrived='完成车辆数（辆）',successful_arrivals='无碰撞完成车辆数（辆）',collision_pair_events='物理碰撞对事件（次）',collision_events_per_1000_departed='每千出发车辆碰撞对事件（次）',collision_vehicle_fraction='曾碰撞车辆比例（%）',completion_fraction='无碰撞完成比例（%）')
    def stat(m,k):
        r=final[(final.method==m)&(final.metric==k)].iloc[0]
        factor=100 if k in ('collision_vehicle_fraction','completion_fraction') else 1
        return f'{r["mean"]*factor:.4f} ± {r["std"]*factor:.4f}'
    def mean(m,k): return final[(final.method==m)&(final.metric==k)]['mean'].iloc[0]
    def imp(b,k): return relative[(relative.baseline==b)&(relative.metric==k)].relative_improvement_percent.iloc[0]
    def point(m,k,t):
        return curves[(curves.method==m)&(curves.metric==k)&(curves.simulation_steps==t)]['mean'].iloc[0]
    def win(m,k,lo,hi):
        a=train[(train.method==m)&train.epoch.between(lo,hi)].groupby('seed')[k].mean()
        return f'{a.mean():.4f} ± {a.std(ddof=1):.4f}'
    keys=['aql','awt','reference_cr_percent','mean_speed','arrived']
    table=pd.DataFrame([{'指标':names[k],'M1':stat('m1',k),'FCFS':stat('fcfs',k),'PPO':stat('ppo',k)} for k in keys])
    extra=pd.DataFrame([{'指标':names[k],'M1':stat('m1',k),'FCFS':stat('fcfs',k),'PPO':stat('ppo',k)} for k in ['successful_arrivals','collision_pair_events','collision_events_per_1000_departed','collision_vehicle_fraction','completion_fraction']])
    changes=pd.DataFrame([{'指标':names[k],'M1相对FCFS改善（%）':f'{imp("fcfs",k):+.2f}','M1相对PPO改善（%）':f'{imp("ppo",k):+.2f}'} for k in keys+['successful_arrivals','collision_events_per_1000_departed']])
    windows=[]
    for m in ('m1','ppo'):
        for k in ['reference_cr_percent','aql','awt','mean_speed','efficiency_reward_mean','arrivals_per_1000_steps','risk_loss']:
            if m=='ppo' and k=='risk_loss': continue
            windows.append({'方法':m.upper(),'指标':k,'Epoch 1–20':win(m,k,1,20),'Epoch 81–100':win(m,k,81,100),'Epoch 151–170':win(m,k,151,170),'Epoch 181–200':win(m,k,181,200)})
    windowtable=pd.DataFrame(windows)
    riskrows=[]
    for r in runs:
        if r['method']!='m1': continue
        q=r['risk_prequential']; p=q['positives']/q['resolved']; base=p*(1-p)
        riskrows.append({'种子':r['seed'],'解析窗口数':q['resolved'],'阳性数':int(q['positives']),
            '召回率（%）':f'{100*q["balanced_score_recall"]:.2f}',
            '误报率（%）':f'{100*q["balanced_score_false_alarm"]:.2f}',
            'Brier':f'{q["brier"]:.6f}','常数先验Brier':f'{base:.6f}',
            '相对常数先验Brier改善（%）':f'{100*(base-q["brier"])/base:+.2f}',
            'Log loss':f'{q["log_loss"]:.6f}'})
    risk_table=pd.DataFrame(riskrows)
    checkpoints=[]
    for t in (250,500,750,1000):
        for m in ('m1','fcfs','ppo'):
            row={'步数':t,'方法':m.upper()}
            for k in keys:
                r=curves[(curves.method==m)&(curves.simulation_steps==t)&(curves.metric==k)].iloc[0]
                row[names[k]]=f'{r["mean"]:.4f} ± {r["std"]:.4f}'
            checkpoints.append(row)
    check_table=pd.DataFrame(checkpoints)
    tables='# 实验统计表\n\n## 完整1000步测试，三种子均值 ± 样本标准差\n\n'+md_table(table)+'\n## 补充安全与通行统计\n\n'+md_table(extra)+'\n## 相对改善\n\n'+md_table(changes)+'\n正数为改善，负数为退化；CR绝对差单位为百分点。\n\n## 训练分窗统计\n\n'+md_table(windowtable)+'\n先每种子窗口内平均，再三种子平均与样本SD。\n\n## 测试累计曲线检查点\n\n'+md_table(check_table)+'\n## 风险预测训练末端诊断\n\n'+md_table(risk_table)
    (O/'tables/results.md').write_text(tables,encoding='utf-8')
    lower_sd={k:100*(1-float(final[(final.method=='m1')&(final.metric==k)]['std'].iloc[0])/float(final[(final.method=='ppo')&(final.metric==k)]['std'].iloc[0])) for k in keys}
    sim=train.groupby('method').simulation_steps.agg(['min','max'])
    risk_first=updates[updates.risk_weight>0].groupby('seed').epoch.min().to_dict()
    risk_full=updates[updates.risk_weight>=1].groupby('seed').epoch.min().to_dict()
    bad=[]
    for seed in (11,23,37):
        a=test[(test.method=='m1')&(test.seed==seed)].iloc[0]
        b=test[(test.method=='ppo')&(test.seed==seed)].iloc[0]
        worse=[names[k] for k in keys if (a[k]>b[k] if k in keys[:3] else a[k]<b[k])]
        bad.append(f'种子{seed}：'+('、'.join(worse)+'逊于同号PPO' if worse else '五项主指标均优于同号PPO'))
    report=f'''# M1、FCFS 与 PPO 的实验结果与分析

## 数据来源与比较范围

本分析采用 `experiments/joint-20261208T141950408833973` 中冻结协议 `joint-progress-20261208 / physical-progress-v4 / reference-cr-v1` 的全部三种子结果。M1和PPO各包含11、23、37三个从零训练的模型，每个模型训练200个Epoch，每个Epoch为1000次环境决策；FCFS为规则控制器，不存在训练阶段。每种方案均保留3次完整测试，每次1000个仿真步，步长1 s。测试使用固定测试流量文件、同号仿真随机种子和最终预算模型，没有按测试表现选择检查点。当前比较共有6次训练和9次测试，并非每个训练模型都遍历3个测试种子的交叉设计。

曲线数据来自1200个训练Epoch的原始物理日志、对应奖励文件、训练更新日志和9份完整测试物理日志。全部训练物理指标逐Epoch重算并与记录核对，测试逐步重算、验证逻辑内容及压缩文件SHA256，再对每个完整种子的结果聚合。均值为三种子等权平均，标准差为样本标准差（ddof=1）。同号种子只保证设计上的对应，不能消除策略改变轨迹和随机数调用后带来的环境差异。M1/PPO的跨种子离散程度混合训练与仿真随机性，FCFS则不包含训练随机性。

图中实线或虚线表示三种子均值，阴影为±1样本标准差，不是置信区间。未进行曲线平滑、插值或缺失值补零。FCFS训练曲线、FCFS/PPO风险模型损失均不适用。CR在累计进入数为0时无定义，保留缺口。三个有效种子不齐全时不绘制该点的聚合值。所有相对改善均为描述性结果，未开展显著性检验，不以仿真时间点或重叠风险窗口冒充独立重复。

## 指标定义与计算口径

令测试时域为T=1000，组集合包含32个路口转向组。q(g,t)为组g在路口前30 m范围内的车辆数，不设停车速度阈值；w(g,t)为该范围内车辆在对应路口累计等待时间的组均值，空组记0。AQL=Σ_tΣ_g q(g,t)/(32T)，单位辆/组；AWT=Σ_tΣ_g w(g,t)/(32T)，单位s。因而AQL不是全网停车队列总长，AWT也不是全部完成车辆的平均行程等待或延误。空组与低占用区域会影响这两个组时间平均指标，对上游积压也不能作全网解释。

平均速度=Σ_tΣ_(v∈V_t) speed(v,t)/Σ_t|V_t|，单位m/s，其中V_t为当前全网在网车辆；这是车辆时间加权平均，不能用单步均速的简单平均替代。完成车辆数N_arr=|∪_t arrived_t|，单位辆，包含曾碰撞而后到达的车辆。补充无碰撞完成数N_safe=|（∪_t arrived_t）−（∪_t collided_t）|；无碰撞完成比例=N_safe/|∪_t departed_t|。固定时域内未完成车辆仍受截尾，不能由这些统计恢复完整行程延误。速度与到达数均已直接记录，并由原始轨迹准确重算，不存在缺失填充。

参考CR=100×Σ_t c_t/Σ_t e_t（%）。c_t是该步SUMO报告的碰撞车辆ID中仍位于指定路口内部者的数量，e_t是相对前一时刻新进入内部路口转向组的计数；同车经过多个路口可多次贡献分母。它不是唯一事故概率，也不是曾碰撞车辆比例。补充物理碰撞对事件数E_pair：无序碰撞车辆对从上一时刻不存在到当前存在时计1次，连续重复报告去重；每千出发车辆事件率=1000E_pair/N_depart。曾碰撞车辆比例=|∪_t collided_t|/N_depart。参考CR与这些物理审计指标分别报告，不混成同一统计量。

每种子先在完整1000步内累加分子、分母并计算指标x_s，再计算均值x̄=Σ_s x_s/3与样本标准差s=√[Σ_s(x_s−x̄)²/2]。不采用各单步CR的平均、不将三种子的所有分子分母合并后再比、不对每种子百分比改善求平均。越小越优指标的相对改善为100×(基线均值−M1均值)/|基线均值|，越大越优则为100×(M1均值−基线均值)/|基线均值|；负值表示退化，基线为0时相对改善无定义。CR绝对差使用百分点。

## 训练演化、收敛与稳定性

训练主要结果见[可比指标总览](figures/training_comparable_overview.png)，全部八项请求指标另有独立PNG/PDF。每个Epoch实际仿真时长为M1 {int(sim.loc['m1','min'])}–{int(sim.loc['m1','max'])}步、PPO {int(sim.loc['ppo','min'])}–{int(sim.loc['ppo','max'])}步，原因是reset及空观测等待也推进仿真。因此原始完成车辆数按方法分面展示，并补充每1000实际仿真步到达量；它只是Episode平均通行率，仍不等于固定流量下的独立容量试验。效率奖励总和对应相同进度公式，但受动作车辆样本数量影响，需同时考察每车辆决策的效率奖励均值。

Epoch 1–20至181–200，M1每车辆决策效率奖励由{win('m1','efficiency_reward_mean',1,20)}变为{win('m1','efficiency_reward_mean',181,200)}，PPO由{win('ppo','efficiency_reward_mean',1,20)}变为{win('ppo','efficiency_reward_mean',181,200)}；该奖励越接近0表示单位动作的归一化前进代价越低。同期M1速度由{win('m1','mean_speed',1,20)}变为{win('m1','mean_speed',181,200)} m/s，PPO由{win('ppo','mean_speed',1,20)}变为{win('ppo','mean_speed',181,200)} m/s。M1参考CR由{win('m1','reference_cr_percent',1,20)}变为{win('m1','reference_cr_percent',181,200)}%，PPO由{win('ppo','reference_cr_percent',1,20)}变为{win('ppo','reference_cr_percent',181,200)}%。这些窗口统计保留全部种子，不能以早期低碰撞自动认定策略已经学成；早期策略、访问状态、风险权重与后期均在变化。

M1最后20个Epoch的AQL为{win('m1','aql',181,200)}辆/组、AWT为{win('m1','awt',181,200)} s，PPO分别为{win('ppo','aql',181,200)}和{win('ppo','awt',181,200)}。各窗口均值、Epoch间波动和跨种子差异保存在训练诊断表中。曲线的阶段变化不能等同严格收敛判定；现有200个Epoch没有预注册稳定阈值，也没有各Epoch冻结测试，无法给出可靠的“第几个Epoch达到最终测试性能”。SAC每10次决策进行一次梯度更新，PPO按1000决策收集rollout并进行多轮优化，二者同Epoch也不是同梯度工作量，不能从横轴推导墙钟收敛速度优势。

M1总奖励含风险塑形，而PPO不含，因此[Total Reward](figures/train_reward_sum.png)按方法分面，只用于各自目标下的演化诊断。共同基础效率项为min(1,max(0,progress)/10)−1，碰撞项为−10×实际碰撞指示；M1另有−3×风险塑形输入。正常到达的终止动作因无最终里程读数而将效率项记0（实现中progress=10）。奖励总和还随实际控制的车辆动作数改变，不能以负值绝对大小直接排列方法优劣。

## 风险预测效果及解释边界

[Risk Model Loss](figures/train_risk_loss.png)为每个种子每Epoch所有实际风险更新BCE损失的均值，再做三种子聚合。没有更新的Epoch缺失，不补零。M1三个种子各完成19801次风险更新，最终gate均为1。实测开始非零权重的Epoch为{risk_first}，首次达到全权重的Epoch为{risk_full}。风险门控在500次有效更新后渐进引入，并在后续1500次更新内升至1；曲线前后阶段对应不同塑形强度，不能将目标变化误读为优化不稳定或单调性能改善。

模型由九个空间token、空间注意力、分轴时间注意力、ego查询读出和固定近时偏置构成；动作按最大加速度3归一化，采用H10真实未来结局标签及删失处理。正负样本按50:50平衡训练，正例先按事件分组抽样以减轻重叠窗口支配。BCE反映被抽样训练分布上的拟合程度，不是自然事故概率校准误差。推理分数用近期平滑先验校正，风险塑形输入为gate×max(0,p_corrected−prior)。该修正依赖类条件分布稳定假设，事件采样和在线策略漂移都可能使假设偏离。

表中给出训练末端最近10000个已揭晓标签窗口的前瞻诊断。预测发生在标签揭晓前，但这些窗口属于在线训练轨迹且可能重叠，不是独立留出测试。召回和误报使用平衡得分0.5阈值，Brier与log loss使用预测时先验校正后的概率估计，两者口径不同。

{md_table(risk_table)}

阳性只占0.25%–0.51%，即使始终给出低风险概率也可能获得较小绝对Brier。种子23的模型Brier高于同窗口常数先验p(1−p)，说明概率预测评分并非所有种子一致改善。这里的常数先验使用该窗口实际标签比例，是事后描述参照，不是额外训练的预测器。较高召回伴随约9%的负例误报，可能对效率造成塑形压力；但现有诊断无法量化这些误报对最终通行的独立影响。冻结测试关闭风险预测器，M1只使用训练得到的确定性actor，不存在测试时在线预测过滤或安全干预。没有无风险SAC等消融，M1对PPO的差异同时涉及优化算法和风险塑形，不能独立证明时空风险模块的因果收益。

## 完整测试结果与相对改善

下表以每种子的完整1000步统计为基本观察值，报告三种子均值±样本标准差。

{md_table(table)}

{md_table(changes)}

相对PPO，M1的AQL降低{imp('ppo','aql'):.2f}%，AWT降低{imp('ppo','awt'):.2f}%，参考CR降低{imp('ppo','reference_cr_percent'):.2f}%，速度提高{imp('ppo','mean_speed'):.2f}%，完成车辆数提高{imp('ppo','arrived'):.2f}%。其中AQL绝对差仅{mean('ppo','aql')-mean('m1','aql'):.6f}辆/组，速度差为{mean('m1','mean_speed')-mean('ppo','mean_speed'):.4f} m/s，到达数差为{mean('m1','arrived')-mean('ppo','arrived'):.2f}辆；效率上的均值收益较小，安全与等待上的描述性差异更大。三种子并非逐一全面占优：{'；'.join(bad)}。因此平均结果不能替代单种子表现，PPO部分运行仍具有更好的局部效率或安全结果。

M1测试CR样本SD为0.0972个百分点，PPO为0.1082个百分点，降低约{lower_sd['reference_cr_percent']:.2f}%；AWT、速度和到达数SD分别比PPO低{lower_sd['awt']:.2f}%、{lower_sd['mean_speed']:.2f}%和{lower_sd['arrived']:.2f}%。这支持当前3个重复中M1若干指标离散程度较小的描述，但CR相对标准差仍约{100*float(final[(final.method=='m1')&(final.metric=='reference_cr_percent')]['std'].iloc[0])/mean('m1','reference_cr_percent'):.1f}%，不能概括为稳定无碰撞。样本量仅3，不进行显著性、可靠性或低事故概率保证。

相对FCFS，M1的AQL降低{imp('fcfs','aql'):.2f}%，AWT降低{imp('fcfs','awt'):.2f}%，速度提高{imp('fcfs','mean_speed'):.2f}%，到达数提高{imp('fcfs','arrived'):.2f}%。参考CR却由FCFS的{mean('fcfs','reference_cr_percent'):.6f}%升至{mean('m1','reference_cr_percent'):.6f}%，绝对增加{mean('m1','reference_cr_percent')-mean('fcfs','reference_cr_percent'):.6f}个百分点，约为其{mean('m1','reference_cr_percent')/mean('fcfs','reference_cr_percent'):.2f}倍。由于FCFS基线接近0，百分比退化较大，应与绝对百分点和事件数共同解释，而非省略这一不利结果。

## 安全性与通行效率的权衡

参考CR的分母随策略变化，因此还需检查独立物理审计。下表并列给出曾碰撞车辆与实际到达结果。

{md_table(extra)}

M1平均物理碰撞对事件为{mean('m1','collision_pair_events'):.2f}次，PPO为{mean('ppo','collision_pair_events'):.2f}次，FCFS为{mean('fcfs','collision_pair_events'):.2f}次。M1每千出发车辆碰撞事件相对PPO下降{imp('ppo','collision_events_per_1000_departed'):.2f}%，说明安全差异不仅来自参考进入计数的分母变化；但其事件量仍明显高于FCFS。M1的曾碰撞车辆比例约{100*mean('m1','collision_vehicle_fraction'):.2f}%，测试安全性不能用0.2047%的参考CR直接替代解释。FCFS三个种子中仅一个无物理碰撞，也不能称为绝对安全。

M1平均到达872辆，其中无碰撞完成{mean('m1','successful_arrivals'):.2f}辆；PPO相应为866辆和{mean('ppo','successful_arrivals'):.2f}辆；FCFS相应为{mean('fcfs','arrived'):.2f}辆和{mean('fcfs','successful_arrivals'):.2f}辆。扣除曾碰撞车辆后，M1对PPO的无碰撞完成数提高{imp('ppo','successful_arrivals'):.2f}%，相对FCFS提高{imp('fcfs','successful_arrivals'):.2f}%，仍保留通行优势，但优势幅度与原始到达量不同。各方法实际出发量也有差异：M1为{test[test.method=='m1'].departed.min()}–{test[test.method=='m1'].departed.max()}辆，FCFS为{test[test.method=='fcfs'].departed.min()}–{test[test.method=='fcfs'].departed.max()}辆，PPO为{test[test.method=='ppo'].departed.min()}–{test[test.method=='ppo'].departed.max()}辆。堵塞影响车辆能否插入网络，不能只比较到达量而忽略暴露与截尾。

FCFS按进入控制区的时刻排序，并依据连接级冲突关系检查占用方向；当前批次放行还会预留通行方向。允许车辆以最大加速度通行，受限车辆根据停车距离减速。这种保守预约与低碰撞、较低平均速度和较高等待的实测组合相容。M1连续加速度控制与进度奖励使其能够保持更高的网络运行速度，但目前没有与FCFS等价的硬预约约束，学习风险惩罚也未消除测试碰撞。该解释由实现和观测共同支持，尚不能以现有三组对比证明单一机制的因果作用。

M1采用SAC双Q、回放和自适应熵系数，PPO采用逐车辆GAE与裁剪目标；二者均基于98维观测输出连续加速度。SAC的离策略数据复用和训练风险塑形可能与当前安全、等待和种子离散度差异有关，PPO策略更新与探索机制也会形成不同状态访问分布。然而缺少无风险SAC、等算力预算和独立风险测试，不能将所有收益归因于时空Transformer，也不能断言PPO本身在相同场景下普遍更差。

## 测试过程与综合评价

[测试总览](figures/test_overview.png)的AQL、AWT、CR和速度均为从第1步到当前步的累计比值，到达量为累计去重计数。这与最终表完全一致，既不代表瞬时交通状态，也不能仅根据末端斜率推断瞬时事故风险。早期速度的累计均值包含低负荷和启动阶段，CR在首次碰撞或进入时可能跳变，后期累计平均会自然平滑；阴影收窄不自动表示控制器本身更稳定。完整曲线每个仿真步均保留，表格另列250、500、750、1000步检查点，便于审查阶段差异而不选择有利片段。

在当前固定测试时域和流量下，M1相对PPO在五项主指标的三种子均值上更优，提升主要体现在安全与等待，速度和到达数均值优势较小；相对FCFS则表现为更高通行效率与更多碰撞的折衷。FCFS适合安全优先的比较端点，M1在平均效率上占优，但并未在安全维度支配FCFS。没有预先给定安全权重或可接受风险阈值，无法将这种折衷压缩成客观的单一综合评分，也不能宣称M1为所有目标下的最佳方案。

结论受三种子、单一nominal流量、1000 s截尾测试及训练/测试场景分布差异限制。没有测量完整行程延误、独立风险集校准、统计显著性和多流量泛化，本分析不对这些方面作外推。全部原始实验保留，新增图表、可追溯数据与文字仅写入本分析目录。

## 实现证据索引

指标累计与重算：[p5_metrics.py](../../src/sac_rwb/algos/p5_metrics.py)第15–112行；组车辆与等待、参考碰撞及奖励：[Env.py](../../src/sac_rwb/Env.py)第204–216、454–481、677–698、899–918行；步长：[sumo_interface.py](../../src/sac_rwb/core/sumo_interface.py)第35、74行。风险网络：[original_models.py](../../src/sac_rwb/algos/original_models.py)；风险采样、先验修正和前瞻诊断：[joint_risk.py](../../src/sac_rwb/algos/joint_risk.py)。M1风险门控与测试禁用：[p5_worker.py](../../scripts/p5_worker.py)第134–148、321–334行；SAC：[SAC.py](../../src/sac_rwb/sac/SAC.py)；PPO和FCFS：[system_baselines.py](../../src/sac_rwb/algos/system_baselines.py)第31–79、196–220、449–525行。
'''
    process=f'''250步时，M1与PPO的AQL均为{point('m1','aql',250):.6f}辆/组，AWT均为{point('m1','awt',250):.6f} s，参考CR均为{point('m1','reference_cr_percent',250):.6f}%，累计到达均为{point('m1','arrived',250):.2f}辆，尚未呈现最终汇总中的优势。500步时M1参考CR为{point('m1','reference_cr_percent',500):.6f}%，高于PPO的{point('ppo','reference_cr_percent',500):.6f}%；750步仍为{point('m1','reference_cr_percent',750):.6f}%对{point('ppo','reference_cr_percent',750):.6f}%，M1在这一中间时段反而较差，AWT也为1.1859 s对PPO的1.1308 s。1000步时，二者累计参考CR已反转为0.204659%对0.348328%。因此不能将最终M1较低的CR表述为整个测试过程始终更安全。

750步时M1累计到达{point('m1','arrived',750):.2f}辆，PPO为{point('ppo','arrived',750):.2f}辆；750至1000步新增到达量分别为{point('m1','arrived',1000)-point('m1','arrived',750):.2f}和{point('ppo','arrived',1000)-point('ppo','arrived',750):.2f}辆，FCFS同期为{point('fcfs','arrived',1000)-point('fcfs','arrived',750):.2f}辆。M1的通行优势主要在测试后段形成，最终仅比PPO多6辆。相对FCFS，M1在250、500、750和1000步的到达量差依次为{point('m1','arrived',250)-point('fcfs','arrived',250):.2f}、{point('m1','arrived',500)-point('fcfs','arrived',500):.2f}、{point('m1','arrived',750)-point('fcfs','arrived',750):.2f}和{point('m1','arrived',1000)-point('fcfs','arrived',1000):.2f}辆。FCFS累计AWT由250步的{point('fcfs','awt',250):.4f} s升至1000步的{point('fcfs','awt',1000):.4f} s；结合较低速度与到达量，显示其保守放行在当前交通条件下伴随等待积累，但四个检查点的参考CR均低于M1。累计等待的变化不意味着各单步瞬时等待都单调上升。

'''
    shift=f'''训练与测试不能直接拼接成同一性能演化轨迹。M1末20个训练Epoch的组时间AWT为{win('m1','awt',181,200)} s，而最终测试为{stat('m1','awt')} s；训练阶段的低等待没有原样保持到测试环境。冻结计划中训练与测试路线标识不同，需求元素总数分别为5203与11237，但这不是1000 s内实际进入量的比值。上述差距与场景访问分布变化相容，也包含训练随机动作与测试确定性actor的差异，不能仅据此断言发生过拟合或风险模型失效。

'''
    tail=train[train.epoch.between(181,200)]
    volatility=tail.groupby(['method','seed'])[['reference_cr_percent','efficiency_reward_mean','awt','mean_speed']].std(ddof=1)
    def vr(m,k):
        x=volatility.loc[m,k]
        return f'{x.min():.4f}–{x.max():.4f}'
    training_extra=f'''曲线中较明显的效率调整发生在前20个Epoch附近，随后速度大体保持在9.14 m/s附近，AQL在约0.022辆/组附近波动；效率已进入平台并不表示安全指标同步改善。M1末20个Epoch参考CR均值比PPO高约{100*(train[(train.method=='m1')&train.epoch.between(181,200)].reference_cr_percent.mean()/train[(train.method=='ppo')&train.epoch.between(181,200)].reference_cr_percent.mean()-1):.2f}%，与最终测试中M1较低的CR形成不同排序。M1风险BCE的Epoch窗口均值由前20个Epoch的{win('m1','risk_loss',1,20)}下降到末20个的{win('m1','risk_loss',181,200)}，同时参考CR未呈相应单调下降，训练拟合改善与闭环安全改善不能等同。

末20个Epoch内，各种子参考CR的Epoch间SD范围为M1 {vr('m1','reference_cr_percent')}、PPO {vr('ppo','reference_cr_percent')}个百分点，二者重叠，不能称M1在训练安全性上始终更稳定。同期AWT的Epoch间SD为M1 {vr('m1','awt')} s、PPO {vr('ppo','awt')} s，后者较大的偶发尖峰与训练图中的波动一致。每车辆决策效率奖励的Epoch间SD分别为{vr('m1','efficiency_reward_mean')}与{vr('ppo','efficiency_reward_mean')}，保留了M1个别种子的波动。这些是固定末段的描述统计，与跨种子阴影有不同含义。

'''
    report=report.replace('## 风险预测效果及解释边界',training_extra+shift+'## 风险预测效果及解释边界')
    report=report.replace('在当前固定测试时域和流量下，',process+'在当前固定测试时域和流量下，')
    (O/'analysis.md').write_text(report,encoding='utf-8')
    print('Wrote analysis.md and tables/results.md')
    print(windowtable.to_string(index=False))
    print(check_table.to_string(index=False))

if __name__=='__main__': main()
