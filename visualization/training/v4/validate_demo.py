"""Five repetitions per algorithm with the final actual GUI data pipeline."""
import json,os,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1];sys.path[:0]=[str(BASE.parent),str(ROOT)]
os.environ['PB2_RUN']='pb2_rules_v4_probe5'
from training.v4.review import gui,RUN,read,write,NAME,sha
model=RUN/'exports/ep000128.model';out=RUN/'final_validation';out.mkdir(exist_ok=True)
cases=[(NAME,130064),('defaultEITstar',130045),('defaultFITstar',130041),('defaultRRTConnect',130064)]
reports={}
for planner,seed in cases:
 rows=[]
 for j in range(5):
  folder=out/f'{planner}_s{seed}_r{j}'
  r=read(folder/'summary.json') if (folder/'summary.json').exists() else gui(model if planner==NAME else None,seed,folder,planner=planner,frames=30000,time_target=.16,demo=True)
  r['folder']=str(folder);rows.append(r)
  print('FINAL_REPEAT',planner,j,r['first_time'],r['first_cost'],r.get('B_values'),r['events'],flush=True)
 reports[planner]=dict(seed=seed,runs=rows,first_time_range=[min(r['first_time'] for r in rows if r['first_time'] is not None),max(r['first_time'] for r in rows if r['first_time'] is not None)])
 write(out/'progress.json',reports)
flit=reports[NAME];latest=flit['first_time_range'][1];cost=flit['runs'][0]['first_cost']
checks={'FLIT':all(r['combined_gate'] for r in flit['runs'])}
for planner in reports:
 if planner==NAME:continue
 flags=[]
 for r in reports[planner]['runs']:
  drops=[(a['cost']-b['cost'])/a['cost'] for a,b in zip(r['events'],r['events'][1:])]
  flags.append(r['covers_window'] and r['first_time'] is not None and r['first_time']>=latest+.01 and latest<=.85*r['first_time'] and r['first_cost']>=1.05*cost and (planner=='defaultRRTConnect' or max(drops,default=0)>=.02))
 reports[planner]['passes']=flags;checks[planner]=all(flags)
report=dict(model=str(model),episode=128,model_sha256=sha(model),reports=reports,checks=checks,
 all_data_gates_passed=all(checks.values()),comparison='selected illustrative seeds on identical frozen geometry; not an unbiased statistical comparison',
 main_configuration_changed=False,actual_window_acceptance='pending')
write(out/'summary.json',report);print('FINAL_GATES',checks,'ALL',report['all_data_gates_passed'],flush=True)
