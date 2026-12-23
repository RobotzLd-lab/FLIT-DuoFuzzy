"""Resolve EIT timing-margin failures without adding artificial delays."""
import json,os,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1];sys.path[:0]=[str(BASE.parent),str(ROOT)];os.environ['PB2_RUN']='pb2_rules_v4_probe5'
from training.v4.review import gui,RUN,read,write
rows=[];strong=[]
for options in [{'radiusFactor':1.001},{'numInitialCollisionChecks':15,'radiusFactor':1.001}]:
 for seed in range(130046,130064):
  folder=RUN/'eit_margin_screen'/f's{seed}_c{options.get("numInitialCollisionChecks",1)}_r{options.get("radiusFactor",1.001)}'
  r=read(folder/'summary.json') if (folder/'summary.json').exists() else gui(None,seed,folder,planner='defaultEITstar',options=options,frames=30000,time_target=.16,demo=True)
  drops=[b['time'] for a,b in zip(r['events'],r['events'][1:]) if (a['cost']-b['cost'])/a['cost']>=.02]
  ok=r['first_time'] is not None and r['first_time']>=.08 and r['first_cost']>=.912 and drops and min(drops)<=.13
  r.update(options=options,folder=str(folder),strong_margin=bool(ok));rows.append(r)
  write(RUN/'eit_margin_screen/progress.json',rows)
  print('EIT_MARGIN',seed,options,r['first_time'],r['first_cost'],drops,'strong',bool(ok),flush=True)
  if ok:strong.append(r)
  if len(strong)>=3:break
 if len(strong)>=3:break
write(RUN/'eit_margin_screen/summary.json',rows)
write(RUN/'eit_margin_screen/candidates.json',strong)
print('EIT_MARGIN_COMPLETE',len(strong),flush=True)
