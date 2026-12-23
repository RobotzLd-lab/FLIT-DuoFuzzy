"""Fast continuous feasibility filter; never use these times as GUI evidence."""
import argparse
import copy
import json
import subprocess
from variant_search import *
from map_search import stats
from training.probe import context_file


def flit(case, seed):
    out=RUN/'native_flit'/case['id']/str(seed)
    if (out/'summary.json').exists():return read(out/'summary.json')
    scene=copy.deepcopy(case['scene']);scene.update(objective='PathLength',maxTime=.22)
    cfg=dict(scene=scene,planner=read(OLD/'prepared_config.json')['planner'],mode='eval',
        seed=seed,trace=True,table=str(MODEL),action_bounds={'K':[1,6]})
    out.mkdir(parents=True,exist_ok=True)
    context_file(cfg,out/'context.json');cfg['native_context_config']=str(out/'context.json')
    write(out/'request.json',cfg)
    p=subprocess.run([str(BASE/'build/pa2_worker')],input=json.dumps(cfg)+'\n',
        cwd=ROOT,capture_output=True,text=True,timeout=30)
    (out/'check.log').write_text(p.stderr)
    r=json.loads(p.stdout);assert r['valid'] and p.returncode==0
    write(out/'trace.json',r)
    bs=[e['action'] for e in r['trace'] if e['kind']=='B' and e['time']<=.15]
    row=dict(map=case['id'],seed=seed,valid=r['valid'],B_values=bs,
        B_span=max(bs)-min(bs) if bs else 0.,B_calls=len(bs),
        **stats(r['solutions'],case['reference_valid_clearance']['cost']))
    write(out/'summary.json',row)
    return row


def baseline(case,planner,seed,options):
    key=planner+'_'+str(seed)+'_'+'_'.join(str(k)+'-'+str(v) for k,v in sorted(options.items()))
    out=RUN/'native_baselines'/case['id']/key
    if (out/'summary.json').exists():return read(out/'summary.json')
    scene={k:v for k,v in case['scene'].items() if k not in ['name','free_volume']};scene['maxTime']=.18
    p=copy.deepcopy(read(RUN/'planner_configs.json')[planner]);p['options'].update(options)
    cfg=dict(experiment=dict(executable='learned_flit_comparison',context=NAME,planner=planner,
        seed=seed,loadDefaultPlannerConfig=False),context={NAME:scene},planner={planner:p},log={'level':'error'})
    write(out/'config.json',cfg)
    process=subprocess.run([str(BUILD/'bin/learned_flit_comparison'),'-c',str(out/'config.json')],
        cwd=BUILD,capture_output=True,text=True,timeout=30)
    (out/'check.log').write_text(process.stdout+process.stderr)
    assert process.returncode==0
    record=json.loads(next(l[len('COMPARISON_RESULT '):] for l in process.stdout.splitlines() if l.startswith('COMPARISON_RESULT ')))
    write(out/'trace.json',record)
    row=dict(map=case['id'],planner=planner,seed=seed,options=options,valid=record['valid'],
        **stats(record['events'],case['reference_valid_clearance']['cost']))
    row['first_ratio']=row['first_cost']/case['reference_valid_clearance']['cost'] if row['first_cost'] else None
    row['final_ratio']=row['final_cost']/case['reference_valid_clearance']['cost'] if row['final_cost'] else None
    row['span']=row['events'][-1]['time']-row['events'][0]['time'] if row['events'] else 0.
    write(out/'summary.json',row)
    return row


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--flit',action='store_true');p.add_argument('--baseline',action='store_true')
    p.add_argument('--maps',nargs='+');p.add_argument('--seeds',nargs='+',type=int,default=[160010])
    p.add_argument('--planners',nargs='+',default=['defaultEITstar','defaultFITstar'])
    p.add_argument('--options',default='{}');a=p.parse_args()
    cases=[c for c in read(RUN/'maps.json') if not a.maps or c['id'] in a.maps]
    rows=[]
    for c in cases:
        for seed in a.seeds:
            if a.flit:
                r=flit(c,seed);rows.append(r)
                print('FLIT',c['id'],seed,r['near_optimal_first'],r['first_time'],r['first_cost'],r['B_span'],flush=True)
            if a.baseline:
                for planner in a.planners:
                    r=baseline(c,planner,seed,json.loads(a.options));rows.append(r)
                    print('BASE',c['id'],planner,seed,r['first_ratio'],r['final_ratio'],r['relative_drop'],r['span'],flush=True)
        write(RUN/('native_flit_summary.json' if a.flit else 'native_baseline_latest.json'),rows)
