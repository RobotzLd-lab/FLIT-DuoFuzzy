"""Development-only ablations of supported runtime parameters; metadata untouched."""
import argparse,os,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=next(p for p in BASE.parents if (p/'ompl/pdt').is_dir())
p=argparse.ArgumentParser();p.add_argument('--run',default='pb2_rules_v3_costfirst');p.add_argument('--episode',type=int,default=384);a=p.parse_args();os.environ['PB2_RUN']=a.run;sys.path[:0]=[str(BASE.parent),str(ROOT)]
from training.v3.compare import *
model=RUN/'exports'/f'ep{a.episode:06d}.model';base=read(RUN/'config.json')['planner'];rows=[]
for checks in [3,15,31,63]:
 opts=dict(base,numInitialCollisionChecks=checks)
 rows.append(evaluate(f'ep{a.episode}_checks{checks}',model=model,options=opts,seeds=range(120010,120014),panel='runtime_screen'))
best=max(rows,key=lambda r:(r['successes'],r['mean_early_utility']));bestopts=best['options']
for initial in [200,250,350]:
 opts=dict(bestopts,initialBatchSize=initial)
 rows.append(evaluate(f'ep{a.episode}_initial{initial}',model=model,options=opts,seeds=range(120010,120014),panel='runtime_screen'))
for factor in [1.03,1.10]:
 opts=dict(bestopts,initialSuboptimalityFactor=factor)
 rows.append(evaluate(f'ep{a.episode}_factor{factor}',model=model,options=opts,seeds=range(120010,120014),panel='runtime_screen'))
for eta in [1.001]:
 opts=dict(bestopts,rgg_eta=eta)
 rows.append(evaluate(f'ep{a.episode}_eta{eta}',model=model,options=opts,seeds=range(120010,120014),panel='runtime_screen'))
for initial in [225,250,275]:
 for factor in [1.,1.1]:
  opts=dict(bestopts,initialBatchSize=initial,initialSuboptimalityFactor=factor,rgg_eta=1.001)
  rows.append(evaluate(f'ep{a.episode}_coupled_initial{initial}_factor{factor}',model=model,options=opts,seeds=range(120010,120014),panel='runtime_screen'))
qualified=[r for r in rows if r['successes']==4 and r['median_first_cost']<=min(s['median_first_cost'] for s in rows if s['successes']==4)*1.03]
best=max(qualified,key=lambda r:r['mean_early_utility'])
write(RUN/'runtime_screen/selected.json',best)
print('RUNTIME_SCREEN_SELECTED',best['case'],best['options'],flush=True)
