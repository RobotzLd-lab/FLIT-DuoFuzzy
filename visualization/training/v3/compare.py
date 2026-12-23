"""Shared native comparisons; frozen geometry, no GUI work inside timing."""
import argparse,copy,hashlib,json,math,os,random,statistics,subprocess,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
ROOT=next(p for p in BASE.parents if (p/'ompl/pdt').is_dir())
RUN=BASE/'runs'/os.environ.get('PB2_RUN','pb2_rules_v3')
NAME='default_FLITSTAR_RULES_V2'

def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
COMPARISON=ROOT/'ompl/pdt/build-fuzzy/bin/learned_flit_comparison'
def planner_configs():
 path=RUN/'baseline_planner_configs.json'
 if not path.exists():
  files={NAME:NAME,'defaultEITstar':'default_eitstar','defaultFITstar':'default_fitstar','defaultRRTConnect':'default_rrtconnect'}
  write(path,{name:read(ROOT/f'ompl/pdt/parameters/defaults/planners/{file}.json')['planner'][name] for name,file in files.items()})
 return read(path)
def configuration(planner=NAME,model=None,options=None,seed=120000,horizon=.4):
 cfg=read(ROOT/'ompl/pdt/parameters/demo/visualization_demo.json')
 cfg['experiment'].update(planner=planner,context='profileB2D',seed=seed,loadDefaultPlannerConfig=False)
 cfg['context']['profileB2D']={'contextFile':str(BASE/'runs/pb2_rules_v2/deployment_context.json'),'maxTime':horizon}
 cfg['planner']={}
 if planner==NAME:
  p=copy.deepcopy(planner_configs()[NAME])
  p['allowPlannerParameterOverrides']=True
  if model:
   p['tensorFile']=str(model)
   trained=read(str(model)+'.json')['planner']
   if 'initialSuboptimalityFactor' not in trained:p['options'].pop('initialSuboptimalityFactor',None)
   p['options'].update({k:v for k,v in trained.items() if k in ('initialBatchSize','numInitialCollisionChecks','radiusFactor','enablePruning','rgg_eta','initialSuboptimalityFactor')})
  p['options'].update(options or {})
  cfg['planner'][NAME]=p
 else:
  cfg['planner'][planner]=copy.deepcopy(planner_configs()[planner])
 return cfg

def metrics(record,reference=.8283870398892779):
 events=[e for e in record['events'] if e['time']<=record['horizon']]
 costs={str(t):next((e['cost'] for e in reversed(events) if e['time']<=t),None) for t in [.05,.1,.2,.4]}
 times={str(eps):next((e['time'] for e in events if e['cost']<=reference*(1+eps)),None) for eps in [.02,.05,.10]}
 # Integral of a steep quality utility rewards early, genuinely short paths.
 early_horizon=min(.4,record['horizon'])
 cuts=sorted({0.,early_horizon,*(e['time'] for e in events if e['time']<early_horizon)})
 area=0.
 for a,b in zip(cuts,cuts[1:]):
  c=next((e['cost'] for e in reversed(events) if e['time']<=a),None)
  u=math.exp(-8*max(0,c/reference-1)) if c is not None else 0.
  area+=u*(math.exp(-a/.12)-math.exp(-b/.12))
 return dict(success=bool(events),first_time=events[0]['time'] if events else None,first_cost=events[0]['cost'] if events else None,
             final_cost=events[-1]['cost'] if events else None,cost_at=costs,time_to_target=times,early_utility=area,
             cost_drops=len(events)-1 if events else 0,largest_drop=max((a['cost']-b['cost'] for a,b in zip(events,events[1:])),default=0.))

def evaluate(case,planner=NAME,model=None,options=None,seeds=range(120000,120008),horizon=.4,panel='development'):
 binary_sha=sha(COMPARISON)
 if options is None and model and Path(model).resolve().parent.parent==RUN.resolve() and (RUN/'deployment_options.json').exists():
  options=read(RUN/'deployment_options.json')
 folder=RUN/panel/case;folder.mkdir(parents=True,exist_ok=True);rows=[]
 for seed in seeds:
  dest=folder/f'{seed}.json'
  if dest.exists():
   record=read(dest)
   if record.get('comparison_binary_sha256',binary_sha)!=binary_sha:
    raise RuntimeError('Comparison binary changed; archive the old measurements before rerunning '+str(dest))
  else:
   cfg=configuration(planner,model,options,seed,horizon);path=folder/f'{seed}_config.json';write(path,cfg)
   result=subprocess.run([str(ROOT/'ompl/pdt/build-fuzzy/bin/learned_flit_comparison'),'-c',str(path)],
       capture_output=True,text=True,cwd=ROOT/'ompl/pdt/build-fuzzy',timeout=horizon+30)
   (folder/f'{seed}.log').write_text(result.stdout+result.stderr)
   if result.returncode:raise RuntimeError(case+' '+result.stderr)
   line=next(s for s in result.stdout.splitlines() if s.startswith('COMPARISON_RESULT '))
   record=json.loads(line[len('COMPARISON_RESULT '):]);record['metrics']=metrics(record)
   record['model_sha256']=sha(model) if model else None
   record['comparison_binary_sha256']=binary_sha
   record['runtime_options']=cfg['planner'][planner]['options']
   record['context_file_sha256']=sha(BASE/'runs/pb2_rules_v2/deployment_context.json')
   write(dest,record)
  rows.append(record)
 m=[r['metrics'] for r in rows]
 summary=dict(case=case,planner=planner,options=options,model=str(model) if model else None,seeds=list(seeds),
  successes=sum(r['success'] for r in m),total=len(m),valid=all(r['valid'] for r in rows),
  mean_early_utility=statistics.mean(r['early_utility'] for r in m),
  median_first_time=statistics.median(r['first_time'] if r['success'] else horizon for r in m),
  median_first_cost=statistics.median(r['first_cost'] for r in m if r['success']) if any(r['success'] for r in m) else None,
  median_final_cost=statistics.median(r['final_cost'] for r in m if r['success']) if any(r['success'] for r in m) else None,
  median_cost_drops=statistics.median(r['cost_drops'] for r in m),
  median_largest_drop=statistics.median(r['largest_drop'] for r in m),
  targets={str(e):dict(hits=sum(r['time_to_target'][str(e)] is not None for r in m),
    censored_median=statistics.median(r['time_to_target'][str(e)] if r['time_to_target'][str(e)] is not None else horizon for r in m)) for e in [.02,.05,.10]})
 write(folder/'summary.json',summary);print(json.dumps(summary),flush=True);return summary

def constant_model(B,K):
 source=BASE/'runs/pb2_rules_v2/exports/ep000320.model';model=read(source);meta=read(str(source)+'.json')
 for kind,value in [('B',B),('K',K)]:model['controllers'][kind]['consequents']=[value]*27
 path=RUN/'reference_policies'/f'constant_B{B}_K{K}.model';write(path,model)
 meta.update(version='pb2_constant_reference_not_trained',table_sha256=sha(path),provenance='Constant-action ablation, not a trained checkpoint')
 write(str(path)+'.json',meta);return path

def prepare():
 RUN.mkdir(parents=True,exist_ok=True)
 protected=[ROOT/'ompl/pdt/parameters/demo/visualization_demo.json',ROOT/f'ompl/pdt/parameters/defaults/planners/{NAME}.json']
 for run in ['pa2_rules_v2','pc2_rules_v2','pd2_rules_v2','pb2_rules_v2']:
  protected.extend((BASE/'runs'/run).glob('exports/*'));protected.extend([BASE/'runs'/run/'config.json',BASE/'runs'/run/'selection.json',BASE/'runs'/run/'deployment_context.json'])
 if not (RUN/'before.json').exists():write(RUN/'before.json',{str(p):sha(p) for p in protected})
 if not (RUN/'source_context.json').exists():write(RUN/'source_context.json',read(BASE/'runs/pb2_rules_v2/deployment_context.json'))

def screen():
 prepare();old=BASE/'runs/pb2_rules_v2/exports/ep000320.model';seeds=range(120000,120008)
 base=[]
 for planner in [NAME,'defaultEITstar','defaultFITstar','defaultRRTConnect']:
  base.append(evaluate('baseline_'+planner,planner,old if planner==NAME else None,seeds=seeds))
 write(RUN/'baseline_summary.json',base)
 grid=[]
 for initial in [20,50,100]:
  for checks in [1,3,15]:
   grid.append(evaluate(f'initial{initial}_checks{checks}',model=old,options={'initialBatchSize':initial,'numInitialCollisionChecks':checks},seeds=range(120010,120014),panel='parameter_screen'))
 best=max(grid,key=lambda s:(s['successes'],s['mean_early_utility']));write(RUN/'parameter_screen/selected.json',best)
 actions=[]
 for B in [50,100,170]:
  for K in [1.05,1.5,2.5]:
   actions.append(evaluate(f'constant_B{B}_K{K}',model=constant_model(B,K),options=best['options'],seeds=range(120020,120024),panel='action_screen'))
 write(RUN/'action_screen/selected.json',max(actions,key=lambda s:(s['successes'],s['mean_early_utility'])))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--screen',action='store_true');p.add_argument('--model',type=Path);p.add_argument('--case');p.add_argument('--independent',action='store_true');a=p.parse_args()
 if a.screen:screen()
 elif a.model:
  evaluate(a.case or a.model.stem,model=a.model,seeds=range(121000,121050) if a.independent else range(120000,120008),
           panel='independent' if a.independent else 'development')
