"""Accept a trained PROFILE_D policy only on joint first-time/first-cost GUI evidence."""
import argparse,copy,shutil
from pathlib import Path
import profile_d_rank as g
from map_search import read,write,sha
RUN=None
CASE=None
MODEL=None
WINDOW=.3
CHOSEN=None

def setup(episode=None):
 global RUN,CASE,MODEL,WINDOW,CHOSEN
 g.setup();CHOSEN=read(g.RUN/'geometry_candidate.json');CASE=CHOSEN['map'];WINDOW=CHOSEN['window'];RUN=Path(CHOSEN.get('training_run',g.BASE/'runs'/('pd2_firstcost_v3_'+CASE['id']+'_train')))
 selected=episode or read(RUN/'selection.json')['selected']['episode'];MODEL=RUN/'exports'/('ep%06d.model'%selected)
 assert selected>0 and MODEL.exists()
 # variant_search's optional cache alias must retain true same-map training provenance.
 alias=RUN/'transfer_feasibility'/CASE['id']/'v5_frozen.model';alias.parent.mkdir(parents=True,exist_ok=True)
 shutil.copy2(MODEL,alias);shutil.copy2(Path(str(MODEL)+'.json'),Path(str(alias)+'.json'))
 g.ds.RUN,g.ds.NAME,g.ds.MODEL=RUN,g.NAME,MODEL
 write(RUN/'before/ompl/pdt/parameters/demo/visualization_demo.json',read(g.RUN/'before/ompl/pdt/parameters/demo/visualization_demo.json'))
 cfgs=read(g.RUN/'planner_configs.json');cfgs[g.ds.FLIT]['options'].update(read(RUN/'config.json')['planner'])
 for r in CHOSEN.get('baseline_rows',[]):cfgs[r['planner']]['options'].update(r.get('options',{}))
 write(RUN/'planner_configs.json',cfgs)
 (RUN/'maps'/CASE['id']).mkdir(parents=True,exist_ok=True);shutil.copy2(g.RUN/'maps'/CASE['id']/'context.json',RUN/'maps'/CASE['id']/'context.json')
 write(RUN/'protected_sha256.json',read(g.RUN/'protected_sha256.json'))

def probe(p,seed,panel=None,repeat=None):
 return g.ds.probe(CASE,p,seed,window=WINDOW,model=MODEL,panel=panel or ('trained_'+MODEL.stem),repeat=repeat,check_binary=RUN/'extended_check/bin/visualization_compatibility_check' if WINDOW>.5 else None)

def search(seeds):
 for seed in seeds:
  l=probe(g.ds.FLIT,seed)
  print('FLIT',seed,l.get('first_time'),l.get('first_cost'),l.get('B_values'),l.get('psi_span'),flush=True)
  if not g.display_dynamic(l) or l.get('first_time') is None or l['first_time']>.14:continue
  f=probe(g.ds.PLANNERS[2],seed)
  print('FIT',seed,f.get('first_time'),f.get('first_cost'),flush=True)
  if not f.get('valid') or f.get('first_time') is None or f['first_time']-l['first_time']<.015 or l['first_cost']>=f['first_cost']:continue
  e=probe(g.ds.PLANNERS[1],seed)
  print('EIT',seed,e.get('first_time'),e.get('first_cost'),flush=True)
  if not e.get('valid') or e.get('first_time') is None or e['first_time']-f['first_time']<.02 or l['first_cost']>=e['first_cost']:continue
  r=probe(g.ds.PLANNERS[3],seed);rows=[l,e,f,r];ok=g.gate(rows,WINDOW)
  print('JOINT',seed,[(x.get('first_time'),x.get('first_cost')) for x in rows],ok,flush=True)
  if ok:
   write(RUN/'candidate.json',dict(map=CASE,seed=seed,window=WINDOW,model=str(MODEL),rows=rows,passed=True,trained_on_this_map=True));return

def verify():
 chosen=read(RUN/'candidate.json');assert Path(chosen['model'])==MODEL
 seed=chosen['seed'];reps=[];panel='validation_'+MODEL.stem
 for rep in range(5):
  rows=[probe(p,seed,panel,rep) for p in g.ds.PLANNERS]
  trace=next((RUN/panel/CASE['id']).glob(g.ds.FLIT+'_s%d_repeat%d_w%03dms/trace.json'%(seed,rep,round(WINDOW*1000))))
  audit=g.audit_rules(read(trace),read(MODEL),WINDOW)
  reps.append(dict(repeat=rep,rows=rows,passed=g.gate(rows,WINDOW),rule_audit=audit))
  write(RUN/'verification.json',dict(candidate=chosen,repetitions=reps,all_passed=len(reps)==5 and all(x['passed'] for x in reps),validation_panel=panel))
  print('REPEAT',rep,[(x.get('first_time'),x.get('first_cost')) for x in rows],reps[-1]['passed'],flush=True)
  if not reps[-1]['passed']:raise RuntimeError('First-time or first-cost requirement failed')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['search','verify']);p.add_argument('--episode',type=int);p.add_argument('--seeds',type=int,nargs='+');a=p.parse_args();setup(a.episode)
 if a.action=='search':search(a.seeds or [CHOSEN['seed']]+[x for x in range(241000,241032) if x!=CHOSEN['seed']])
 else:verify()
