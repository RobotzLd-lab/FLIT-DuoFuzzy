"""Small PB2 feasibility panel; record actual executed B/K, never synthetic changes."""
import json, os, sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
ROOT=BASE.parents[1]
sys.path[:0]=[str(BASE.parent),str(ROOT)]
from training.probe import context_file, Constant
from training.v2.train import runtime, write
RUN=BASE/'runs/pb2_rules_v4_first'
OUT=RUN/'small_batch_probe'; OUT.mkdir(exist_ok=True)
old=json.loads((BASE/'runs/pb2_rules_v3_balanced/config.json').read_text())
rows=[]
for initial in [20,50,100,150]:
 for checks in [3,15]:
  cfg=json.loads(json.dumps(old));cfg['scene']['maxTime']=.3
  cfg['planner'].update(initialBatchSize=initial,numInitialCollisionChecks=checks,rgg_eta=1.001)
  ctx=context_file(cfg,OUT/f'n{initial}_c{checks}_context.json')
  for seed in range(130020,130024):
   dest=OUT/f'n{initial}_c{checks}_s{seed}.json'
   if dest.exists():r=json.loads(dest.read_text())
   else:
    r=runtime.episode(cfg,seed,{'B':Constant(70),'K':Constant(1.3)},0,
     {'B_lookup_seconds':1e-6,'K_lookup_seconds':1e-6},dest.with_suffix('.log'),ctx,False)
    write(dest,r)
   events=[e for e in r['trace'] if e['time']<=.15]; sol=[s for s in r['solutions'] if s['time']<=.15]
   row=dict(initial=initial,checks=checks,seed=seed,valid=r['valid'],
     first_time=sol[0]['time'] if sol else None,first_cost=sol[0]['cost'] if sol else None,
     B_calls_015=sum(e['kind']=='B' for e in events),K_calls_015=sum(e['kind']=='K' for e in events))
   rows.append(row); print(json.dumps(row),flush=True)
write(OUT/'summary.json',rows)
