"""Joint 0.15-second acceptance on one actual GUI trajectory."""
import argparse
import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
sys.path[:0]=[str(Path(__file__).parent)]
from map_search import read,write,sha,BUILD

FLIT='default_FLITSTAR_RULES_V2'


def configuration(run,planner,seed,model=None,options=None):
    cfg=read(ROOT/'ompl/pdt/parameters/demo/visualization_demo.json')
    cfg['experiment'].update(executable='visualization_compatibility_check',planner=planner,
        context='profileB2D',seed=seed,loadDefaultPlannerConfig=False,
        maxIterations=240000,compatibilityFrames=30000,compatibilityTimeSeconds=.16,
        learnedStepsPerFrame=64,showLearnedRules=True,
        precomputePlanningTimeSeconds=.16,demoPlanningWindowSeconds=.15,
        plotCostAgainstTime=True,costPlotTimeMax=.15,costPlotRange=[.70,1.8],replayFactor=.01)
    cfg['context']={'profileB2D':{'contextFile':str(run/'deployment_context.json')}}
    if planner==FLIT:
        p=read(ROOT/'ompl/pdt/parameters/defaults/planners/default_FLITSTAR_RULES_V2.json')['planner'][FLIT]
        p['tensorFile']=str(model);p['options'].update(read(run/'prepared_config.json')['planner'])
        p['report']['name']='FLIT* fuzzy multiroute V5'
    else:
        p=read(run/'baseline_planner_configs.json')[planner]
    p['options'].update(options or {})
    cfg['planner']={planner:p}
    return cfg


def probe(run,planner,seed,out,model=None,options=None):
    if (out/'summary.json').exists():
        cached=read(out/'summary.json')
        if cached['binary_sha256']!=sha(BUILD/'bin/visualization_compatibility_check'):
            raise RuntimeError('Binary differs from previous trace')
        if model and cached['model_sha256']!=sha(model):
            raise RuntimeError('Model differs from previous trace')
        if cached.get('options',{})!=(options or {}):
            raise RuntimeError('Parameters differ from previous trace')
        return cached
    cfg=configuration(run,planner,seed,model,options)
    cfg['experiment']['compatibilityOutput']=str(out/'trace.json')
    write(out/'config.json',cfg)
    p=subprocess.run([str(BUILD/'bin/visualization_compatibility_check'),'-c',str(out/'config.json')],
        cwd=BUILD,capture_output=True,text=True,timeout=60)
    (out/'check.log').write_text(p.stdout+p.stderr)
    if p.returncode:
        raise RuntimeError(p.stdout+p.stderr)
    record=read(out/'trace.json');rows=[r for r in record['frames'] if r['time']<=.15]
    previous=math.inf;events=[]
    for r in rows:
        if r['cost'] is not None and r['cost']<previous:
            events.append(dict(time=r['time'],cost=r['cost']));previous=r['cost']
    ref=read(run/'prepared_config.json')['reward']['reference_cost']
    report=dict(seed=seed,planner=planner,events=events,first_time=events[0]['time'] if events else None,
        first_cost=events[0]['cost'] if events else None,valid=record['valid'],
        relative_drop=1-events[-1]['cost']/events[0]['cost'] if events else 0.,
        binary_sha256=sha(BUILD/'bin/visualization_compatibility_check'),options=options or {},
        reference=ref,covers_window=record['frames'][-1]['time']>=.15)
    if planner==FLIT:
        batches=[];old_id=1;psis=[];ks=[];calls=0;errors=[]
        policy=read(model)
        for r in rows:
            if r['batch_id']>old_id:
                assert r['new_samples']==r['batch_size']==r['B']
                batches.append(r['B']);old_id=r['batch_id']
            if r['K_calls']>calls:
                psis.append(r['psi']);ks.append(r['requested_K']);calls=r['K_calls']
            for kind in ['B','K']:
                weights=r[kind+'_rule_weights']
                if not weights:
                    continue
                c=policy['controllers'][kind]
                z=(np.array(r[kind+'_observation'])[:,None]-np.array(c['centers']))/np.array(c['sigmas'])
                mu=-.5*z*z
                logits=np.array([mu[0,i]+mu[1,j]+mu[2,k] for i in range(3) for j in range(3) for k in range(3)])
                w=np.exp(logits-logits.max());w/=w.sum()
                assert np.max(np.abs(w-np.array(weights)))<1e-10
                value=float(np.dot(weights,c['consequents']))
                if kind=='B':
                    value=math.floor(value+.5)
                errors.append(abs(value-r['B' if kind=='B' else 'psi']))
        span=lambda a:max(a)-min(a) if a else 0.
        report.update(B_values=batches,B_span=span(batches),distinct_B=len(set(batches)),
            clear_B_jumps=sum(abs(a-b)>=10 for a,b in zip(batches,batches[1:])),
            psi_span=span(psis),distinct_K=len(set(ks)),reconstruction_error=max(errors,default=None),
            model_sha256=sha(model),model_episode=read(Path(str(model)+'.json'))['episode'])
        report['joint_flit_gate']=bool(events) and events[0]['cost']<=ref*1.05 and len(set(batches))>=3 and span(batches)>=30 and report['clear_B_jumps']>=2 and span(psis)>=.3 and len(set(ks))>=3
    write(out/'summary.json',report)
    print('GUI',json.dumps(report),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--model',type=Path)
    p.add_argument('--planner',default=FLIT);p.add_argument('--seeds',type=int,nargs='+',required=True)
    p.add_argument('--panel',default='gui_screen');a=p.parse_args()
    run=BASE/'runs'/a.run;rows=[]
    for seed in a.seeds:
        label=(a.model.stem+'_' if a.model else '')+a.planner+'_s'+str(seed)
        rows.append(probe(run,a.planner,seed,run/a.panel/label,a.model.resolve() if a.model else None))
        write(run/a.panel/'summary.json',rows)
