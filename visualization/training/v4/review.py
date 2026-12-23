"""Audit the SAME 0.15 s training/native/GUI trajectory, including real commits."""
import argparse, json, math, os, subprocess, sys
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
sys.path[:0]=[str(BASE.parent),str(ROOT)]
os.environ.setdefault('PB2_RUN','pb2_rules_v4_first')
from training.v3.compare import configuration,read,write,sha,NAME,RUN

def worker_gate(result, model, window=.15):
 trace=[e for e in result['trace'] if e['time']<=window]
 commits=[e for e in result['batches'] if e['committed'] and e['time']<=window]
 b=[e['requested'] for e in commits]
 k=[e['action'] for e in trace if e['kind']=='K']
 sol=[e for e in result['solutions'] if e['time']<=window]
 return dict(seed=result['seed'],first_time=sol[0]['time'] if sol else None,
  first_cost=sol[0]['cost'] if sol else None,valid=result['valid'],
  B_commits=len(b),distinct_B=len(set(b)),B_span=max(b)-min(b) if b else 0,
  psi_span=max(k)-min(k) if k else 0,
  combined_gate=bool(sol) and sol[0]['cost']<=.8283870398892779*1.05 and len(set(b))>=3 and max(b)-min(b)>=30 and bool(k) and max(k)-min(k)>=.3)

def gui(model,seed,out,options=None,planner=NAME,frames=750,time_target=None,demo=False):
 out.mkdir(parents=True,exist_ok=True)
 cfg=configuration(planner,model,options,seed,.8)
 if planner!=NAME and options:
  cfg['planner'][planner]['options'].update(options)
 cfg['experiment'].update(maxIterations=frames,compatibilityFrames=frames,
  compatibilityOutput=str(out/'trace.json'),showLearnedRules=True)
 if time_target is not None:
  cfg['experiment']['compatibilityTimeSeconds']=time_target
 if demo:
  cfg['experiment'].update(precomputePlanningTimeSeconds=.16,demoPlanningWindowSeconds=.15,
   plotCostAgainstTime=True,costPlotTimeMax=.15,costPlotRange=[.82,1.4],replayFactor=.01)
 write(out/'config.json',cfg)
 command=[str(ROOT/'ompl/pdt/build-fuzzy/bin/visualization_compatibility_check'),'-c',str(out/'config.json')]
 p=subprocess.run(command,cwd=ROOT/'ompl/pdt/build-fuzzy',capture_output=True,text=True,timeout=60)
 (out/'check.log').write_text(p.stdout+p.stderr)
 if p.returncode:raise RuntimeError(p.stdout+p.stderr)
 record=read(out/'trace.json');rows=[r for r in record['frames'] if r['time']<=.15]
 events=[];previous=math.inf
 for r in rows:
  if r['cost'] is not None and r['cost']<previous:
   events.append({'time':r['time'],'cost':r['cost']});previous=r['cost']
 report=dict(seed=seed,planner=planner,events=events,
  first_time=events[0]['time'] if events else None,first_cost=events[0]['cost'] if events else None,
  valid=record['valid'],frames_015=len(rows),last_frame_time=record['frames'][-1]['time'],
  covers_window=record['frames'][-1]['time']>=.15,
  executable_sha256=sha(ROOT/'ompl/pdt/build-fuzzy/bin/visualization_compatibility_check'))
 if planner==NAME:
  b=[];ps=[];ks=[];groups={};old_id=1;prev_calls=0;errors=[]
  m=read(model)
  for r in rows:
   if r['batch_id']>old_id:
    # Batch id 1 is the FIXED initial batch and is deliberately excluded.
    if r['batch_size']!=r['B'] or r['new_samples']!=r['batch_size']:raise RuntimeError('B commit does not match samples')
    b.append(r['batch_size']);old_id=r['batch_id']
   if r['K_calls']>prev_calls:
    ps.append(r['psi']);ks.append(r['requested_K']);groups.setdefault(r['batch_id'],[]).append(r['psi']);prev_calls=r['K_calls']
   for kind in ['B','K']:
    weights=r[kind+'_rule_weights'];obs=r[kind+'_observation']
    if not weights:continue
    c=m['controllers'][kind]
    z=(np.array(obs)[:,None]-np.array(c['centers']))/np.array(c['sigmas'])
    mu=-.5*z*z
    logits=np.array([mu[0,i]+mu[1,j]+mu[2,k] for i in range(3) for j in range(3) for k in range(3)])
    expected=np.exp(logits-logits.max());expected/=expected.sum()
    if np.max(np.abs(expected-np.array(weights)))>1e-10:raise RuntimeError('Recorded rule activation differs from model')
    value=float(np.dot(weights,c['consequents']))
    if kind=='B':value=math.floor(value+.5)
    errors.append(abs(value-r['B' if kind=='B' else 'psi']))
  span=lambda v:max(v)-min(v) if v else 0
  report.update(B_commits=len(b),B_values=b,distinct_B=len(set(b)),B_span=span(b),
   psi_span=span(ps),distinct_requested_K=len(set(ks)),same_batch_psi_span=max((span(v) for v in groups.values()),default=0),
   rule_reconstruction_error=max(errors,default=None))
  report['combined_gate']=bool(events) and report['covers_window'] and events[0]['cost']<=.8283870398892779*1.05 and len(set(b))>=3 and span(b)>=30 and span(ps)>=.3 and len(set(ks))>=3
 write(out/'summary.json',report);return report

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--gui-model',type=Path);p.add_argument('--seed',type=int,default=98005);a=p.parse_args()
 if a.gui_model:
  print(json.dumps(gui(a.gui_model.resolve(),a.seed,RUN/'gui_review'/f'{a.gui_model.stem}_s{a.seed}')),flush=True)
 else:
  reports=[]
  for folder in sorted((RUN/'development').glob('ep*')):
   if not (folder/'summary.json').exists():continue
   rows=[worker_gate(read(path),None) for path in folder.glob('*.json') if path.stem!='summary']
   reports.append(dict(episode=int(folder.name[2:]),runs=rows,combined_passes=sum(r['combined_gate'] for r in rows)))
  write(RUN/'pilot_window_review.json',reports)
  for r in reports:
   print('WINDOW',r['episode'],'pass',r['combined_passes'],'B_commits',[x['B_commits'] for x in r['runs']], 'min_first_cost',min((x['first_cost'] for x in r['runs'] if x['first_cost']),default=None),flush=True)
