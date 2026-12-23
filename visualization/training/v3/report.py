"""Publish measured curves, explicit limitations and concise deployment instructions."""
import argparse,json,os,statistics,subprocess,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=next(p for p in BASE.parents if (p/'ompl/pdt').is_dir())
p=argparse.ArgumentParser();p.add_argument('--run',default='pb2_rules_v3_costfirst');a=p.parse_args();os.environ['PB2_RUN']=a.run;sys.path[:0]=[str(BASE.parent),str(ROOT)]
from training.v3.compare import RUN,NAME,read,write,evaluate
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=RUN/'validation';summary=read(out/'final_summary.json');comparison=read(out/'four_algorithm_comparison.json');cfg=read(RUN/'config.json')
selection=read(RUN/'selection.json');model=RUN/'exports'/('ep%06d.model'%selection['selected']['episode'])
colors={NAME:'#7A469A','defaultEITstar':'#D48832','defaultFITstar':'#287EAE','defaultRRTConnect':'#4B9762'}
labels={NAME:'FLIT V3','defaultEITstar':'EIT*','defaultFITstar':'FIT*','defaultRRTConnect':'RRT-Connect'}
fig,axes=plt.subplots(2,2,figsize=(12,8));grid=np.linspace(0,3,601)
for row in comparison['algorithms']:
 name=row['planner'];records=[read(RUN/'independent_comparison'/name/f'{seed}.json') for seed in row['seeds']]
 first=[next((e['time'] for e in r['events'] if e['time']<=3),float('inf')) for r in records]
 target=[next((e['time'] for e in r['events'] if e['cost']<=cfg['reward']['reference_cost']*1.05 and e['time']<=3),float('inf')) for r in records]
 for ax,times,title in [(axes[0,0],first,'Exact first-solution success'),(axes[0,1],target,'Reach within 5% of best-known reference')]:
  ax.plot(grid,[sum(t<=x for t in times)/len(times) for x in grid],color=colors[name],label=labels[name]);ax.set_title(title);ax.set_ylabel('Fraction of all 50 runs');ax.set_ylim(0,1.02)
 matrix=np.array([[next((e['cost'] for e in reversed(r['events']) if e['time']<=t),np.inf) for t in grid] for r in records])
 median=np.median(matrix,axis=0);median[~np.isfinite(median)]=np.nan
 for ax,limit in [(axes[1,0],.4),(axes[1,1],3.)]:
  ax.step(grid,median,where='post',color=colors[name],label=labels[name]);ax.set_xlim(0,limit);ax.set_ylabel('Median incumbent path length');ax.set_title('Early quality' if limit<1 else 'Full 3-second quality')
for ax in axes[1]:ax.set_ylim(bottom=.80)
axes[0,0].set_xlim(0,.3);axes[0,1].set_xlim(0,1.5)
for ax in axes.flat:ax.set_xlabel('Native planning time (seconds)');ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('PB2 / frozen map / 50 untouched seeds / real native trajectories');fig.tight_layout(rect=(0,.035,1,.95))
fig.text(.5,.01,'Median curves combine 50 seeds. RRT-Connect changes reflect newly solved seeds, not per-run optimization.',ha='center',fontsize=9)
fig.savefig(out/'comparison.png',dpi=160);fig.savefig(out/'comparison.svg');plt.close(fig)
# A separately labeled development-seed example, not a substitute for the 50-run panel.
demo=[]
for name in colors:
 demo.append(evaluate('demo_'+name,name,model if name==NAME else None,seeds=[selection['demo_seed']],horizon=3.,panel='demo_comparison'))
fig,axes=plt.subplots(1,2,figsize=(12,4))
for row in demo:
 name=row['planner'];record=read(RUN/'demo_comparison'/('demo_'+name)/f"{selection['demo_seed']}.json")
 events=[e for e in record['events'] if e['time']<=3]
 if events:
  x=[e['time'] for e in events]+[3.];y=[e['cost'] for e in events]+[events[-1]['cost']]
  for ax in axes:ax.step(x,y,where='post',color=colors[name],label=labels[name]);ax.plot(x[0],y[0],'o',ms=4,color=colors[name])
 else:
  for ax in axes:ax.plot([],[],color=colors[name],label=labels[name]+' (no solution)')
axes[0].set_xlim(0,.4);axes[1].set_xlim(0,3)
for ax in axes:ax.set_xlabel('Native planning time (seconds)');ax.set_ylabel('Actual incumbent path length');ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('Development illustration / seed '+str(selection['demo_seed'])+' / dots mark first solutions');fig.tight_layout(rect=(0,0,1,.9));fig.savefig(out/'demo_cost_jumps.png',dpi=160);plt.close(fig)
def number(x):return '—' if x is None else f'{x:.4f}'
lines=['# PB2 V3 训练与比较记录','',f"新实验：`{RUN.name}`；选定第 {selection['selected']['episode']} 回合。旧 V2 与其他配置模型保留。",'',
 f"本次目标同时覆盖早期路径质量、规划时间与真实 B/K 模糊规则可视化。使用固定地图，不为基线制造次优解或人为 cost 跳变。参考 cost = {cfg['reward']['reference_cost']:.9f}，是已验证路径的最佳已知值，不宣称证明全局最优。",'',
 '计时为原生连续规划，包含规划器构建、setup与推理，不包含模型加载、GUI绘制及事后路径有效性验证。','',
 '| 算法 | 成功/50（3秒） | 首解时间中位数（秒） | 首解 cost 中位数 | 3秒 cost 中位数 | 达到参考+5%的时间中位数（秒，未达到按3秒截尾） | cost下降次数中位数 | 最大单次cost下降幅度中位数 |',
 '| --- | --- | --- | --- | --- | --- | --- | --- |']
for s in comparison['algorithms']:
 lines.append(f"| {labels[s['planner']]} | {s['successes']}/50 | {number(s['median_first_time'])} | {number(s['median_first_cost'])} | {number(s['median_final_cost'])} | {number(s['targets']['0.05']['censored_median'])} | {s['median_cost_drops']} | {number(s['median_largest_drop'])} |")
lines+=['','前0.4秒早期质量效用均值：'+ '；'.join(labels[s['planner']]+' '+number(s['mean_early_utility']) for s in comparison['algorithms'])+'。','']
lines+=['','## 验收状态','',f"- 独立短预算路径检查：{summary['independent_successes']}/{summary['independent_total']} 成功；所有返回路径有效。",
 f"- 实际回放 B 跨度：{summary['visual']['B_span']:.1f}；ψK 范围：{summary['visual']['psi_range']}；请求 K 范围：{summary['visual']['requested_K_range']}。",
 f"- 固定回放 B 决策数与跨度目标：{summary['visual']['demo_targets_met']}。",
 f"- 相对三个基线的全部性能指标优势是否验证：{summary['full_advantage_verified']}。",
 f"- 原有开发幅度指标用原来的3秒预算单独验证：`{json.dumps(summary['visual_target_checks'],ensure_ascii=False)}`。0.4秒训练评估与完整回放的决策次数分开统计。",
 f"- 3秒开发评估：B决策数中位数 {summary['visual_development_3s']['median_B_calls']:.1f}，B P90−P10中位数 {summary['visual_development_3s']['median_B_p90_p10']:.2f}，同图规模ψK P90−P10中位数 {summary['visual_development_3s']['median_same_q_psi_p90_p10']:.4f}。",
 '- 实际 GUI 窗口由用户最终验收；已验证同一规划步进和数据线程，并检查真实快照图。','',
 '各项优势检查（True表示满足该项条件：成功数不低于、最终cost不高于，其余为严格优于全部三个基线）：','', '```json',json.dumps(summary['performance_advantages'],ensure_ascii=False,indent=2),'```','',
 '标志按原始中位数严格比较；四舍五入后相同仍可能出现False。这不是统计显著性检验。首解及最终cost为成功运行的条件中位数，无解运行仍计入成功率和截尾时间。','',
 '普通 RRTConnect 为非 anytime 基线；这里保留其实际轨迹，没有加入重复重启或额外平滑来制造下降。','',
 '图件：`comparison.png` 为 50 次独立结果；`demo_cost_jumps.png` 为单个开发种子的真实 cost 阶梯，单独标注；`demo_controls.png`、`demo_geometry.png` 为实际可视化快照分析。','',
 '注意：50种子的中位数曲线会随更多种子求解而变化，尤其RRTConnect的汇总曲线下降不代表单次运行在优化；判断单次cost跳变请看单次轨迹及对应事件记录。','',
 '## 训练改动','',
 '- 每回合有效规划预算 0.4 秒；折扣半衰期 0.12 秒。奖励包括真实质量改善、达到参考+5%/+2%的事件与早期质量占用积分，不奖励动画波动或拖延首解。',
 '- 原生比较另报早期质量效用：前0.4秒内，对 `u(c)=exp(-8·max(c/c_ref−1,0))` 按 `exp(-t/0.12)` 加权积分并除以0.12；无解阶段效用为0。它是选模和消融统计量，不等同于训练总回报。',
 '- 保留两个 27 规则 TSK Actor、三个 G/L/I 原始观测和独立 DDPG Critic/replay；新初始化，不导入旧 Actor/Critic/replay。',
 f"- 规划器训练参数：`{json.dumps(cfg['planner'])}`。有限的 initialSuboptimalityFactor 从首解前启用代价约束，clear 后也保持；旧模型缺省行为保留。",
 f"- 实际部署参数覆盖：`{json.dumps(summary['runtime_overrides'])}`；为空时与训练参数一致。初始批次与搜索优先级的变化属于本次方法配置的一部分，不能将全部收益归因于训练权重。",
 '- 先用开发种子做原生性能与实际回放选模，锁定后再运行 50 个新种子；独立结果不用于重新选模。','',
 '完整配置、检查点、训练回合与开发评估保存在实验目录。`validation/final_selection_lock.json` 固定模型与测试身份。','']
lines+=['## 消融与试训记录','',
 '| 方案（同一组50个独立种子，0.4秒） | 成功数 | 首解时间中位数 | 首解cost中位数 | 早期质量效用均值 |',
 '| --- | --- | --- | --- | --- |']
for label,key in [('原 PB2 V2','previous_model'),('固定 B=100、ψK=1.05（非训练模型）','constant_action_ablation')]:
 s=comparison[key];lines.append(f"| {label} | {s['successes']}/50 | {number(s['median_first_time'])} | {number(s['median_first_cost'])} | {number(s['mean_early_utility'])} |")
if comparison['constant_action_ablation']['mean_early_utility']>=.95*comparison['algorithms'][0]['mean_early_utility']:
 lines+=['','固定动作对照的首解表现与当前模型接近，本次结果尚不足以证明重训权重是首解改善的主要来源；搜索参数调整也是整体方法的一部分。','']
lines+=['',
 '- `pb2_rules_v3`：首组128回合试训，首解质量改善不足，停止扩训。',
 '- `pb2_rules_v3_costfirst`：384回合试训，首解质量改善，但真实回放中B变化不足，未作为最终模型。',
 '- 当前实验重新初始化，扩大规则后件的初始分布，并降低B分支学习率；性能奖励不包含B/K变化奖励。',
 '- 基线使用冻结的各自默认参数，未降低碰撞检查精度或添加人为延迟。50次测试顺序按种子随机排列。',
 '- RRTConnect 的cost从实际注册的精确路径读取；通用bestCost接口不支持它。已修正早期比较工具漏记路径的问题，原始记录和修正身份保存在 `validation/measurement_revision_1/`、`validation/measurement_correction.json`；模型和部署参数未据此调整。',
 '- 全面优势是待验证目标；若统计检查为False，本模型只作为已训练候选交付，不宣称已达成该目标。','']
adoption=RUN/'runtime_verification/adoption.json'
if adoption.exists():
 d=read(adoption);b=d['base'];v=d['proposal']
 lines+=['## 部署参数的开发验证','',
  f"固定所选权重，用8个开发种子验证：首解时间中位数 {b['median_first_time']:.4f} → {v['median_first_time']:.4f} 秒，首解cost中位数 {b['median_first_cost']:.4f} → {v['median_first_cost']:.4f}，早期质量效用 {b['mean_early_utility']:.4f} → {v['mean_early_utility']:.4f}。这些开发结果用于参数选择，不能替代上方50种子的独立结果。",
  '',selection['runtime_parameter_selection']['reason'],'']
(RUN/'RESULTS.md').write_text('\n'.join(lines))
print(RUN/'RESULTS.md')
