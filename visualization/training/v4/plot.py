"""Standalone outcome plots; actual development/checkpoint and GUI event data."""
import json,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parents[1]
fig,axes=plt.subplots(1,3,figsize=(13,3.6),constrained_layout=True)
for name,label in [('pb2_rules_v4_first','Initial batch 20'),('pb2_rules_v4_probe5','Probe batch 5')]:
 run=BASE/'runs'/name
 rows=[json.loads(p.read_text()) for p in sorted((run/'development').glob('*/summary.json'))]
 if not rows:continue
 for ax,key in zip(axes,['median_first_cost','median_first_time','mean_J']):
  ax.plot([r['episode'] for r in rows],[r[key] for r in rows],marker='o',label=label)
axes[0].axhline(.8283870398892779*1.05,color='gray',ls='--',label='First-cost target (1.05 x ref)')
for ax,title in zip(axes,['Median first solution cost','Median first solution time (s)','Mean discounted return']):
 ax.set(xlabel='Checkpoint episode',title=title);ax.grid(alpha=.2)
axes[0].legend(fontsize=8)
fig.suptitle('PB2 development: 8 seeds per checkpoint, exploration OFF; pilots differ in initialization and calibration',fontsize=10)
out=BASE/'runs/pb2_rules_v4_probe5';fig.savefig(out/'pilot_learning.png',dpi=160);plt.close(fig)
selected=out/'candidate_review.json'
if selected.exists():
 r=json.loads(selected.read_text());trace=json.loads(Path(r['trace']).read_text());rows=[x for x in trace['frames'] if x['time']<=.15]
 fig,axs=plt.subplots(3,1,figsize=(8,7),sharex=True,constrained_layout=True)
 t=[x['time'] for x in rows]
 axs[0].step(t,[x['cost'] if x['cost'] is not None else float('nan') for x in rows],where='post',label='Actual GUI incumbent')
 axs[0].axhline(.8283870398892779*1.05,color='gray',ls='--',label='First-cost target');axs[0].set_ylabel('Cost');axs[0].legend()
 axs[1].step(t,[x['B'] if x['B_calls'] else float('nan') for x in rows],where='post');axs[1].set_ylabel('Model B')
 axs[2].step(t,[x['psi'] if x['K_calls'] else float('nan') for x in rows],where='post');axs[2].set(xlabel='Actual GUI planning time (s)',ylabel='Model psi K',xlim=(0,.15))
 for ax in axs:ax.grid(alpha=.2)
 fig.suptitle(f"Candidate ep{r['episode']}, seed {r['seed']}: numerical gate {r['combined_gate']}; visual acceptance pending")
 fig.savefig(out/'candidate_controls_015.png',dpi=160)
final=out/'final_validation/summary.json'
if final.exists():
 data=json.loads(final.read_text());fig,ax=plt.subplots(figsize=(9,4.5),constrained_layout=True)
 for name,label in [('default_FLITSTAR_RULES_V2','FLIT V4'),('defaultEITstar','EIT*'),('defaultFITstar','FIT*'),('defaultRRTConnect','RRTConnect')]:
  case=data['reports'][name];events=case['runs'][0]['events']
  if not events:continue
  times=[e['time'] for e in events]+[.15];costs=[e['cost'] for e in events]+[events[-1]['cost']]
  ax.step(times,costs,where='post',label=f"{label} (seed {case['seed']})")
  ax.scatter(times[0],costs[0],s=22)
 ax.set(xlim=(0,.15),ylim=(.82,1.4),xlabel='Actual GUI data-thread planning time (s)',ylabel='Incumbent cost',
  title='Selected PB2 cases: actual events, same fixed map, different seeds')
 ax.grid(alpha=.2);ax.legend(fontsize=9)
 fig.savefig(out/'four_algorithm_cases_015.png',dpi=160)
print('PLOTS_WRITTEN',flush=True)
