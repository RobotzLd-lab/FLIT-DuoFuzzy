"""Verify promising runtime changes on development seeds before any holdout."""
import argparse,os,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
ROOT=next(p for p in BASE.parents if (p/'ompl/pdt').is_dir())
p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args()
os.environ['PB2_RUN']=a.run;sys.path[:0]=[str(BASE.parent),str(ROOT)]
from training.v3.compare import *
cfg=read(RUN/'config.json');selection=read(RUN/'selection.json')
ep=selection['selected']['episode'];model=RUN/'exports'/f'ep{ep:06d}.model'
seeds=cfg['experiment']['development_seeds'];options=cfg['planner']
base=evaluate('base',model=model,options=options,seeds=seeds,panel='runtime_verification')
screens=[read(p) for p in (RUN/'runtime_screen').glob(f'ep{ep}_*/summary.json')]
screens=[r for r in screens if r['successes']==4 and r['valid']]
floor=min(r['median_first_cost'] for r in screens)*1.03
screens=[r for r in screens if r['median_first_cost']<=floor and r['options']!=options]
screens.sort(key=lambda r:r['mean_early_utility'],reverse=True)
rows=[]
for r in screens[:3]:
 rows.append(evaluate(r['case'],model=model,options=r['options'],seeds=seeds,panel='runtime_verification'))
global_best=max(r['mean_early_utility'] for r in read(RUN/'v3_final_review.json')['candidates'])
def qualifies(r):
 if r['successes']!=len(seeds) or not r['valid'] or r['mean_early_utility']<.95*global_best:return False
 faster=(r['median_first_time']<=.9*base['median_first_time'] and
         r['median_first_cost']<=1.02*base['median_first_cost'] and
         r['mean_early_utility']>=.98*base['mean_early_utility'])
 better=(r['mean_early_utility']>=1.03*base['mean_early_utility'] and
         r['median_first_time']<=base['median_first_time'] and
         r['median_first_cost']<=1.01*base['median_first_cost'])
 return faster or better
eligible=[r for r in rows if qualifies(r)]
winner=max(eligible,key=lambda r:r['mean_early_utility']) if eligible else None
report={'episode':ep,'base':base,'tested':rows,'proposal':winner,
 'independent_seeds_used':False,'visualization_review_required_before_adoption':True,
 'criterion':'8/8 valid; within 5% of best checkpoint utility; either >=10% faster first solution with <=2% first-cost and <=2% utility tradeoff, or >=3% utility gain without first-time regression and <=1% first-cost tradeoff'}
write(RUN/'runtime_verification/decision.json',report)
if winner:
 changed={k:v for k,v in winner['options'].items() if options.get(k)!=v}
 write(RUN/'runtime_verification/proposed_options.json',changed)
 print('RUNTIME_PROPOSAL',changed,flush=True)
else:print('RUNTIME_RETAIN_TRAINING_PARAMETERS',flush=True)
