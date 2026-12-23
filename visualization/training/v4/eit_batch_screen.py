"""Small supported EIT batch-size panel and repeat verification."""
import json,os,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1];sys.path[:0]=[str(BASE.parent),str(ROOT)];os.environ['PB2_RUN']='pb2_rules_v4_probe5'
from training.v4.review import gui,RUN,read,write
final=read(RUN/'final_validation/summary.json');flit=final['reports']['default_FLITSTAR_RULES_V2'];latest=flit['first_time_range'][1];cost=flit['runs'][0]['first_cost'];reports=[]
def passed(r):
 drops=[(a['cost']-b['cost'])/a['cost'] for a,b in zip(r['events'],r['events'][1:])]
 return r['first_time'] is not None and r['first_time']>=latest+.01 and latest<=.85*r['first_time'] and r['first_cost']>=1.05*cost and max(drops,default=0)>=.02
for b in [125,150,175,200,100]:
 for c in ([31,63] if b!=100 else [63,127]):
  options={'batchSize':b,'radiusFactor':1.001,'numInitialCollisionChecks':c};seed=130051
  folder=RUN/'eit_batch_screen'/f'b{b}_c{c}_r0'
  r=read(folder/'summary.json') if (folder/'summary.json').exists() else gui(None,seed,folder,planner='defaultEITstar',options=options,frames=30000,time_target=.16,demo=True)
  r['folder']=str(folder);rows=[r];flags=[passed(r)]
  print('EIT_BATCH',options,r['events'],flags[0],flush=True)
  if flags[0]:
   for j in range(1,5):
    folder=RUN/'eit_batch_screen'/f'b{b}_c{c}_r{j}'
    s=read(folder/'summary.json') if (folder/'summary.json').exists() else gui(None,seed,folder,planner='defaultEITstar',options=options,frames=30000,time_target=.16,demo=True)
    s['folder']=str(folder);rows.append(s);flags.append(passed(s));print('EIT_BATCH_REPEAT',b,c,j,s['events'],flags[-1],flush=True)
  report=dict(seed=seed,options=options,runs=rows,passes=flags,first_time_range=[min(r['first_time'] for r in rows if r['first_time'] is not None),max(r['first_time'] for r in rows if r['first_time'] is not None)])
  reports.append(report);write(RUN/'eit_batch_screen/progress.json',reports)
  if len(flags)==5 and all(flags):
   final['reports']['defaultEITstar']=report;final['checks']['defaultEITstar']=True;final['all_data_gates_passed']=all(final['checks'].values());write(RUN/'final_validation/summary.json',final)
   write(RUN/'eit_batch_screen/summary.json',reports);print('EIT_LOCKED',options,'ALL',final['all_data_gates_passed'],flush=True);sys.exit(0)
write(RUN/'eit_batch_screen/summary.json',reports)
