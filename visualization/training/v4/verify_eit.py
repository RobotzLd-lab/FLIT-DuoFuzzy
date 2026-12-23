"""Choose a repeatable EIT case with an early, visible genuine improvement."""
import json,os,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1];sys.path[:0]=[str(BASE.parent),str(ROOT)];os.environ['PB2_RUN']='pb2_rules_v4_probe5'
from training.v4.review import gui,RUN,read,write
final=read(RUN/'final_validation/summary.json');flit=final['reports']['default_FLITSTAR_RULES_V2'];latest=flit['first_time_range'][1];cost=flit['runs'][0]['first_cost']
cases=[(130051,{'radiusFactor':1.001,'numInitialCollisionChecks':31}),
 (130049,{'radiusFactor':1.001,'numInitialCollisionChecks':15}),
 (130047,{})]
reports=[]
for index,(seed,options) in enumerate(cases):
 rows=[];flags=[]
 for j in range(5):
  folder=RUN/'eit_repeat_verification'/f'case{index}_s{seed}_r{j}'
  r=read(folder/'summary.json') if (folder/'summary.json').exists() else gui(None,seed,folder,planner='defaultEITstar',options=options,frames=30000,time_target=.16,demo=True)
  drops=[(a['cost']-b['cost'])/a['cost'] for a,b in zip(r['events'],r['events'][1:])]
  ok=r['first_time'] is not None and r['first_time']>=latest+.01 and latest<=.85*r['first_time'] and r['first_cost']>=1.05*cost and max(drops,default=0)>=.02
  r['folder']=str(folder);rows.append(r);flags.append(ok)
  print('EIT_REPEAT',index,seed,j,r['first_time'],r['first_cost'],r['events'],'pass',ok,flush=True)
 report=dict(seed=seed,options=options,runs=rows,passes=flags,first_time_range=[min(r['first_time'] for r in rows),max(r['first_time'] for r in rows)])
 reports.append(report);write(RUN/'eit_repeat_verification/progress.json',reports)
 if all(flags):
  final['reports']['defaultEITstar']=report;final['checks']['defaultEITstar']=True;final['all_data_gates_passed']=all(final['checks'].values())
  final['previous_EIT_case']=read(RUN/'final_validation/summary.json')['reports']['defaultEITstar']
  write(RUN/'final_validation/summary.json',final);print('EIT_LOCKED',seed,options,'ALL',final['all_data_gates_passed'],flush=True);break
write(RUN/'eit_repeat_verification/summary.json',reports)
