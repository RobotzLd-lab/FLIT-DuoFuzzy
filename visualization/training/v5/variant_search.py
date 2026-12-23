"""V6: irregular ProfileB; screen actual displayed path histories.

Keep the V5 trained model frozen during map feasibility screening. Never change
the installed map or planner defaults while searching. All timings below come
from the real GUI data thread, not from the Python geometry reference.
"""
import argparse
import copy
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np

from map_search import BASE, ROOT, BUILD, NAME, START, GOAL, read, write, sha
from map_search import reference, box, blocked, interior, rectangle_union_area

RUN = BASE / 'runs/pb2_variant_v6'
OLD = BASE / 'runs/pb2_multiroute_v5_m009_pilot2'
FLIT = 'default_FLITSTAR_RULES_V2'
MODEL = OLD / 'exports/ep000128.model'
PLANNERS = [FLIT, 'defaultEITstar', 'defaultFITstar', 'defaultRRTConnect']


def components(obstacles):
    boxes = [box(r) for r in obstacles]
    groups = list(range(len(boxes)))
    def find(i):
        while groups[i] != i:
            i = groups[i]
        return i
    for i, a in enumerate(boxes):
        for j, b in enumerate(boxes[:i]):
            if min(a[1], b[1]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[2], b[2]):
                groups[find(i)] = find(j)
    return len(set(find(i) for i in range(len(boxes))))


def generate(count):
    from pathlib import Path
    import os
    import json
    target = RUN / 'maps.json'
    if target.exists():
        return
    cases = json.loads(Path(os.environ['FLIT_CASES_FILE']).read_text(encoding='utf-8'))
    if not isinstance(cases, list) or not cases:
        raise ValueError('Provide a non-empty list of experiment inputs')
    for item in cases:
        key = item['id']
        if not key.isalnum():
            raise ValueError('Expected an alphanumeric case ID')
        write(RUN/'maps'/key/'map.json', item)
    write(target, cases)


def point_segment(p, a, b):
    v=np.array(b)-a
    t=np.clip(np.dot(np.array(p)-a,v)/max(np.dot(v,v),1e-30),0,1)
    return float(np.linalg.norm(np.array(p)-(a+t*v)))


def separation(first, last):
    if not first or not last:
        return 0.
    samples=[]
    for a,b in zip(first,first[1:]):
        samples.extend((np.array(a)*(1-t)+np.array(b)*t).tolist() for t in np.linspace(0,1,9))
    return max(min(point_segment(p,np.array(a),np.array(b)) for a,b in zip(last,last[1:])) for p in samples)


def probe(case, planner, seed, options=None, panel='screen', repeat=None, window=.15, model=None, check_binary=None):
    options = options or {}
    key = planner+'_s'+str(seed)
    if options:
        key += '_'+'_'.join(str(k)+'-'+str(v) for k,v in sorted(options.items()))
    if repeat is not None:
        key += '_repeat'+str(repeat)
    if window != .15:
        key += '_w%03dms'%round(window*1000)
    out = RUN / panel / case['id'] / key
    if (out/'summary.json').exists():
        return read(out/'summary.json')
    cfg = read(RUN/'before/ompl/pdt/parameters/demo/visualization_demo.json')
    cfg['experiment'].update(executable='visualization_compatibility_check', planner=planner,
        context=NAME, seed=seed, loadDefaultPlannerConfig=False,
        maxIterations=240000, compatibilityFrames=30000, compatibilityTimeSeconds=window+.01,
        precomputePlanningTimeSeconds=window+.01, demoPlanningWindowSeconds=window,
        costPlotTimeMax=window,
        learnedStepsPerFrame=64, showLearnedRules=True,
        compatibilityOutput=str(out/'trace.json'))
    cfg['experiment'].pop('costPlotRange',None)
    cfg['context']={NAME:{'contextFile':str(RUN/'maps'/case['id']/'context.json')}}
    p=copy.deepcopy(read(RUN/'planner_configs.json')[planner])
    p['options'].update(options)
    if planner==FLIT:
        # Keep original weights and metadata immutable. A separate deployment
        # adapter states explicitly that this map has not trained the policy.
        adapter=RUN/'transfer_feasibility'/case['id']/'v5_frozen.model'
        if not adapter.exists():
            adapter.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(MODEL,adapter)
            meta=read(Path(str(MODEL)+'.json'))
            source_scene=meta['scene']
            meta['scene']=copy.deepcopy(case['scene'])
            meta['scene']['objective']='PathLength'
            meta['version']='v6_map_transfer_feasibility_NOT_map_trained'
            meta['source_training_scene']=source_scene
            meta['source_geometry_sha256']=meta.pop('geometry_sha256')
            meta['geometry_sha256']=sha(RUN/'maps'/case['id']/'context.json')
            meta['provenance']=dict(source_model=str(MODEL),source_metadata=str(MODEL)+'.json',
                source_sha256=sha(MODEL),unchanged_policy_weights=True,
                source_episode=meta['episode'],trained_on_this_map=False,
                role='Map feasibility only; explicit new deployment geometry for frozen V5 weights')
            write(Path(str(adapter)+'.json'),meta)
            assert sha(adapter)==sha(MODEL)
        p['tensorFile']=str(model if model is not None else adapter)
    cfg['planner']={planner:p}
    write(out/'config.json', cfg)
    checker = Path(check_binary) if check_binary is not None else BUILD/'bin/visualization_compatibility_check'
    done=subprocess.run([str(checker),'-c',str(out/'config.json')],
        cwd=BUILD,capture_output=True,text=True,timeout=60)
    (out/'check.log').write_text(done.stdout+done.stderr)
    if done.returncode:
        row=dict(map=case['id'],planner=planner,seed=seed,options=options,
            valid=False,error=done.stdout[-1000:]+done.stderr[-1000:])
        write(out/'summary.json',row)
        return row
    data=read(out/'trace.json');frames=[r for r in data['frames'] if r['time']<=window]
    events=[dict(time=r['time'],cost=r['cost'],path=r['solution_path']) for r in frames if 'solution_path' in r]
    ref=case['reference_valid_clearance']['cost']
    row=dict(map=case['id'],planner=planner,seed=seed,options=options,valid=data['valid'],
        events=events,first_time=events[0]['time'] if events else None,
        first_cost=events[0]['cost'] if events else None,
        first_ratio=events[0]['cost']/ref if events else None,
        final_ratio=events[-1]['cost']/ref if events else None,
        relative_drop=1-events[-1]['cost']/events[0]['cost'] if events else 0.,
        optimization_span=events[-1]['time']-events[0]['time'] if events else 0.,
        improvement_steps=sum(b['cost']<=a['cost']*.985 for a,b in zip(events,events[1:])),
        path_separation=separation(events[0]['path'],events[-1]['path']) if len(events)>1 else 0.,
        covers_window=data['frames'][-1]['time']>=window,window=window,
        binary_sha256=sha(checker))
    if planner==FLIT:
        batches=[];old_id=1;psis=[];ks=[];calls=0
        for r in frames:
            if r['batch_id']>old_id:
                assert r['new_samples']==r['batch_size']==r['B']
                batches.append(r['B']);old_id=r['batch_id']
            if r['K_calls']>calls:
                psis.append(r['psi']);ks.append(r['requested_K']);calls=r['K_calls']
        span=lambda v:max(v)-min(v) if v else 0.
        row.update(B_values=batches,B_span=span(batches),distinct_B=len(set(batches)),
            clear_B_jumps=sum(abs(a-b)>=10 for a,b in zip(batches,batches[1:])),
            psi_span=span(psis),distinct_K=len(set(ks)),model_sha256=sha(Path(p['tensorFile'])))
        row['flit_gate']=bool(events) and row['first_ratio']<=1.05 and row['distinct_B']>=3 and row['B_span']>=30 and row['clear_B_jumps']>=2 and row['psi_span']>=.3 and row['distinct_K']>=3
        near=next((e for e in events if e['cost']<=ref*1.05),None)
        row['near_time']=near['time'] if near else None
        row['near_cost']=near['cost'] if near else None
        row['near_path']=near['path'] if near else None
        row['route_mode']='near_first' if near and near==events[0] else 'large_route_switch' if near else 'no_near_route'
        row['route_drop']=1-near['cost']/events[0]['cost'] if near else 0.
        row['route_separation']=separation(events[0]['path'],near['path']) if near else 0.
        dynamic=row['distinct_B']>=3 and row['B_span']>=30 and row['clear_B_jumps']>=2 and row['psi_span']>=.3 and row['distinct_K']>=3
        quick_near=near and near['time']<=min(.14,window*.70)
        row['flit_visual_gate']=bool(dynamic and quick_near and (row['route_mode']=='near_first' or
            (row['route_drop']>=.15 and row['route_separation']>=.10)))
    else:
        row['detour_gate']=bool(events) and row['first_ratio']>=1.25 and row['final_ratio']<=1.10 and row['optimization_span']>=.035 and row['improvement_steps']>=2 and row['path_separation']>=.10
    write(out/'summary.json',row)
    return row


def summarize(rows):
    ranks=[]
    for case in read(RUN/'maps.json'):
        rs=[r for r in rows if r['map']==case['id'] and r['valid']]
        if not rs:
            continue
        flits=[r for r in rs if r['planner']==FLIT]
        eis=[r for r in rs if r['planner']=='defaultEITstar']
        fis=[r for r in rs if r['planner']=='defaultFITstar']
        merit=lambda r: (8*bool(r.get('detour_gate')) + min(r.get('relative_drop',0),.4)*6 +
            min(r.get('path_separation',0),.4)*4 + (2 if r.get('final_ratio') and r['final_ratio']<=1.1 else 0) +
            min(r.get('optimization_span',0),.12)*5)
        e=max(eis,key=merit,default={});f=max(fis,key=merit,default={})
        best_flit=max(flits,key=lambda r:8*bool(r.get('flit_gate'))+(3 if r.get('first_ratio') and r['first_ratio']<=1.05 else 0)+min(r.get('B_span',0),60)/30,default={})
        rank=dict(map=case['id'], score=merit(e)+merit(f)+8*bool(best_flit.get('flit_gate')),
            flit=best_flit,eit=e,fit=f)
        ranks.append(rank)
    result=dict(completed=len(rows),ranking=sorted(ranks,key=lambda r:r['score'],reverse=True))
    write(RUN/'screen_progress.json',result)
    return result


def screen(ids,seeds,planners,panel,options):
    cases=[c for c in read(RUN/'maps.json') if not ids or c['id'] in ids]
    rows=[]
    for p in (RUN/panel).glob('*/*/summary.json'):
        rows.append(read(p))
    known={(r['map'],r['planner'],r['seed'],json.dumps(r.get('options',{}),sort_keys=True)) for r in rows}
    for case in cases:
        for seed in seeds:
            for planner in planners:
                key=(case['id'],planner,seed,json.dumps(options,sort_keys=True))
                if key not in known:
                    rows.append(probe(case,planner,seed,options,panel))
        result=summarize(rows)
        current=next(r for r in result['ranking'] if r['map']==case['id'])
        brief=lambda r:{k:r.get(k) for k in ['seed','first_time','first_ratio','final_ratio','improvement_steps','optimization_span','path_separation','flit_gate','detour_gate','B_span']}
        print('SCREEN',case['id'],'score',round(current['score'],2),json.dumps({k:brief(current[k]) for k in ['flit','eit','fit']}),flush=True)
    write(RUN/(panel+'_summary.json'),rows)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--generate',action='store_true');p.add_argument('--count',type=int,default=64)
    p.add_argument('--screen',action='store_true');p.add_argument('--maps',nargs='+');p.add_argument('--seeds',nargs='+',type=int,default=[160000])
    p.add_argument('--planners',nargs='+',default=PLANNERS[:3]);p.add_argument('--panel',default='screen');p.add_argument('--options',default='{}')
    a=p.parse_args()
    if a.generate:generate(a.count)
    if a.screen:screen(a.maps,a.seeds,a.planners,a.panel,json.loads(a.options))
