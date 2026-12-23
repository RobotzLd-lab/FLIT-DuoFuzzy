"""Development-only limits of the unchanged two-controller action space."""
import itertools,os,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=next(p for p in BASE.parents if (p/'ompl/pdt').is_dir())
os.environ.setdefault('PB2_RUN','pb2_rules_v4_first');sys.path[:0]=[str(BASE.parent),str(ROOT)]
from training.v3.compare import *
seeds=range(130010,130014);rows=[]
for planner in ['defaultEITstar','defaultFITstar','defaultRRTConnect']:
 rows.append(evaluate('baseline_'+planner,planner,seeds=seeds,horizon=.2,panel='first_screen'))
old=BASE/'runs/pb2_rules_v3_balanced/exports/ep000128.model'
rows.append(evaluate('current_v3',model=old,options={'initialBatchSize':250,'rgg_eta':1.001},seeds=seeds,horizon=.2,panel='first_screen'))
for j,(initial,factor,K,checks) in enumerate(itertools.product([100,200,300,500],[1.,1.1],[1.05,1.6,2.5,4.],[3,15])):
 model=constant_model(100,K)
 options={'initialBatchSize':initial,'numInitialCollisionChecks':checks,'initialSuboptimalityFactor':factor,'rgg_eta':1.001}
 rows.append(evaluate(f'n{initial}_f{factor}_k{K}_c{checks}',model=model,options=options,seeds=seeds,horizon=.2,panel='first_screen'))
 write(RUN/'first_screen/progress.json',{'cases':j+1,'total':64,'latest':rows[-1]})
write(RUN/'first_screen/summaries.json',rows)
trained=[r for r in rows if r['planner']==NAME and r['successes']==4]
write(RUN/'first_screen/frontier.json',[r for r in trained if not any(s['median_first_time']<=r['median_first_time'] and s['median_first_cost']<=r['median_first_cost'] and (s['median_first_time']<r['median_first_time'] or s['median_first_cost']<r['median_first_cost']) for s in trained)])
print('FIRST_SCREEN_COMPLETE',flush=True)
