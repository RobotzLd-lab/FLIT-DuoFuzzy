"""Repeat qualified FLIT trajectories and measure SAME-seed default baselines."""
import json,os,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
sys.path[:0]=[str(BASE.parent),str(ROOT)]
os.environ['PB2_RUN']='pb2_rules_v4_probe5'
from training.v4.review import gui,RUN,read,write,NAME
rows=[r for r in read(RUN/'gui_screen/summary.json') if r['combined_gate']]
if not rows:raise RuntimeError('No qualified FLIT trajectory')
reports=[]
for row in rows:
 ep=row['episode'];seed=row['seed'];model=RUN/'exports'/f'ep{ep:06d}.model'
 repeats=[]
 for j in range(5):
  out=RUN/'demo_repeats'/f'ep{ep:06d}_s{seed}'/f'r{j}'
  r=read(out/'summary.json') if (out/'summary.json').exists() else gui(model,seed,out,frames=750)
  repeats.append(r);print('FLIT_REPEAT',ep,seed,j,r['first_time'],r['B_values'],r['combined_gate'],flush=True)
 report=dict(episode=ep,seed=seed,model=str(model),repeats=repeats,all_pass=all(r['combined_gate'] for r in repeats))
 if report['all_pass']:
  report['first_time_range']=[min(r['first_time'] for r in repeats),max(r['first_time'] for r in repeats)]
  report['first_cost']=repeats[0]['first_cost']
  baseline=[]
  for planner in ['defaultEITstar','defaultFITstar','defaultRRTConnect']:
   out=RUN/'baseline_gui'/f'default_{planner}_s{seed}'
   r=read(out/'summary.json') if (out/'summary.json').exists() else gui(None,seed,out,planner=planner,frames=900)
   baseline.append(r);print('BASELINE_DEFAULT',planner,r['first_time'],r['first_cost'],r['events'],flush=True)
  report['default_baselines']=baseline
 reports.append(report)
write(RUN/'demo_repeats/summary.json',reports)
print('REPEAT_AND_DEFAULT_COMPLETE',flush=True)
