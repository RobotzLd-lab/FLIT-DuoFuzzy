"""Sequential candidate screening on the actual GUI data thread; no parallel timing."""
import argparse,json,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
sys.path[:0]=[str(BASE.parent),str(ROOT)]
from training.v4.review import gui,RUN,NAME,read,write,sha
p=argparse.ArgumentParser();p.add_argument('--episodes',type=int,nargs='+',default=[128,192]);p.add_argument('--seeds',type=int,nargs='+',default=[98005]+list(range(130040,130072)));a=p.parse_args()
rows=[]
for ep in a.episodes:
 model=RUN/'exports'/f'ep{ep:06d}.model'
 for seed in a.seeds:
  out=RUN/'gui_screen'/f'ep{ep:06d}_s{seed}'
  if (out/'summary.json').exists():
   r=read(out/'summary.json')
   if r['executable_sha256']!=sha(ROOT/'ompl/pdt/build-fuzzy/bin/visualization_compatibility_check'):raise RuntimeError('GUI probe binary changed')
  else:r=gui(model,seed,out,frames=450)
  r.update(episode=ep,model=str(model),model_sha256=sha(model));rows.append(r)
  write(RUN/'gui_screen/progress.json',{'completed':len(rows),'total':len(a.episodes)*len(a.seeds),'latest':r})
  print('GUI_SCREEN',ep,seed,'first',r['first_time'],r['first_cost'],'B',r['B_values'],'psi',r['psi_span'],'pass',r['combined_gate'],flush=True)
write(RUN/'gui_screen/summary.json',rows)
