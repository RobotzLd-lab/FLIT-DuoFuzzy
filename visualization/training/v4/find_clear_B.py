"""Check qualitative B visibility using real additional seed trajectories."""
import json,os,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1];sys.path[:0]=[str(BASE.parent),str(ROOT)];os.environ['PB2_RUN']='pb2_rules_v4_probe5'
from training.v4.review import gui,RUN,read,write
rows=[]
for ep in [128,192]:
 model=RUN/'exports'/f'ep{ep:06d}.model'
 for seed in range(130072,130136):
  folder=RUN/'clear_B_screen'/f'ep{ep}_s{seed}'
  r=read(folder/'summary.json') if (folder/'summary.json').exists() else gui(model,seed,folder,frames=900,time_target=None,demo=True)
  b=r['B_values'];jumps=[abs(a-b) for a,b in zip(b,b[1:])]
  r.update(episode=ep,model=str(model),folder=str(folder),clear_B_jumps=sum(x>=10 for x in jumps))
  rows.append(r);write(RUN/'clear_B_screen/progress.json',rows)
  print('CLEAR_B',ep,seed,r['first_time'],r['first_cost'],b,r['combined_gate'],'jumps',r['clear_B_jumps'],flush=True)
  if r['combined_gate'] and r['first_time']<=.061 and r['clear_B_jumps']>=2:
   write(RUN/'clear_B_screen/selected.json',r);write(RUN/'clear_B_screen/summary.json',rows);print('CLEAR_B_FOUND',ep,seed,flush=True);sys.exit(0)
write(RUN/'clear_B_screen/summary.json',rows)
print('CLEAR_B_SCREEN_COMPLETE_NO_STRONGER_CASE',flush=True)
