"""Fixed multiroute PB2 candidates, geometry references and sequential screening.

Default baselines are loaded explicitly. Constant TSK policies are untrained
diagnostic controls; their timings are not mixed with final GUI measurements.
"""
import argparse
import copy
import hashlib
import heapq
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
sys.path[:0] = [str(BASE.parent), str(ROOT)]
from training.probe import rectangle_union_area, context_file

RUN = BASE / 'runs/pb2_multiroute_v5'
BUILD = ROOT / 'ompl/pdt/build-fuzzy'
NAME = 'profileB2D'
PLANNERS = dict(defaultEITstar='default_eitstar', defaultFITstar='default_fitstar',
                defaultRRTConnect='default_rrtconnect')
START, GOAL = [-.1, -.1], [.4, .4]


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def box(row, clearance=0.):
    c, w = row['center'], row['widths']
    return (max(-.5, c[0]-w[0]/2-clearance), min(.5, c[0]+w[0]/2+clearance),
            max(-.5, c[1]-w[1]/2-clearance), min(.5, c[1]+w[1]/2+clearance))


def interior(point, b):
    return b[0]+1e-11 < point[0] < b[1]-1e-11 and b[2]+1e-11 < point[1] < b[3]-1e-11


def blocked(a, b, rectangle):
    """True if a segment intersects the OPEN interior of an axis-aligned box."""
    low, high = 0., 1.
    for i, lo, hi in [(0, rectangle[0], rectangle[1]), (1, rectangle[2], rectangle[3])]:
        delta = b[i]-a[i]
        if abs(delta) < 1e-14:
            if a[i] <= lo+1e-11 or a[i] >= hi-1e-11:
                return False
        else:
            x, y = sorted(((lo-a[i])/delta, (hi-a[i])/delta))
            low, high = max(low, x), min(high, y)
            if high-low <= 1e-11:
                return False
    return high-low > 1e-11


def reference(obstacles, clearance=0., start=START, goal=GOAL):
    """Visibility graph including union-boundary intersections of rectangles.

    Clearance zero gives the point-robot shortest-path infimum. Positive
    clearance gives an upper-bound path subsequently checked by native OMPL.
    """
    boxes = [box(r, clearance) for r in obstacles]
    candidates = set()
    for a, b, c, d in boxes:
        candidates.update([(a,c), (a,d), (b,c), (b,d)])
    for a,b,c,d in boxes:
        for e,f,g,h in boxes:
            for x in (a,b):
                for y in (g,h):
                    if e-1e-11 <= x <= f+1e-11 and c-1e-11 <= y <= d+1e-11:
                        candidates.add((x,y))
    vertices = [tuple(start), tuple(goal)] + sorted(p for p in candidates
        if all(not interior(p, b) for b in boxes) and p not in (tuple(start),tuple(goal)))
    if any(interior(p,b) for p in vertices[:2] for b in boxes):
        return None
    adjacency = [[] for _ in vertices]
    for i,a in enumerate(vertices):
        for j in range(i):
            b = vertices[j]
            if not any(blocked(a,b,r) for r in boxes):
                cost = math.dist(a,b)
                adjacency[i].append((j,cost)); adjacency[j].append((i,cost))
    distances, parent, queue = [math.inf]*len(vertices), {}, [(0.,0)]
    distances[0] = 0.
    while queue:
        cost,i = heapq.heappop(queue)
        if cost != distances[i]:
            continue
        if i == 1:
            path = [vertices[1]]
            while i != 0:
                i = parent[i]; path.append(vertices[i])
            return dict(cost=cost,path=path[::-1],clearance=clearance,vertices=len(vertices))
        for j,edge in adjacency[i]:
            if cost+edge < distances[j]:
                distances[j] = cost+edge; parent[j] = i
                heapq.heappush(queue,(cost+edge,j))
    return None


def rectangle(x0,x1,y0,y1):
    return dict(center=[(x0+x1)/2,(y0+y1)/2], widths=[x1-x0,y1-y0])


def generate():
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
    # Independent policies with constant consequents; no trained checkpoint reused.
    for B,K in [(40,1.2),(100,2.),(180,4.5)]:
        model=dict(format='flit_explicit_tsk_v2',rule_order=[[i,j,k] for i in range(3) for j in range(3) for k in range(3)],controllers={})
        for kind,value,bounds in [('B',B,[20,200]),('K',K,[1,6])]:
            model['controllers'][kind]=dict(centers=[[.2,.5,.8]]*3,sigmas=[[.2]*3]*3,
                consequents=[value]*27,bounds=bounds,
                center_limits=[[[.05,.3],[.35,.65],[.7,.95]]]*3,width_limits=[.005,.45])
        path=RUN/'controls'/('B%s_K%s.model'%(B,K));write(path,model)
        write(Path(str(path)+'.json'),dict(kind='flit_explicit_fuzzy_ddpg_v2',inference_contract='fuzzy_rules_ddpg_v2',
            observation_version='flit_observation_v1',action_bounds={'B':[20,200],'K':[1,6]},
            version='v5_untrained_constant_diagnostic',table_sha256=sha(path),provenance='New constant TSK diagnostic, no learning, no historical checkpoint'))


def stats(events,ref):
    events=[e for e in events if e['time']<=.15]
    return dict(first_time=events[0]['time'] if events else None,
        first_cost=events[0]['cost'] if events else None,
        near_optimal_first=bool(events) and events[0]['cost']<=ref*1.05,
        final_cost=events[-1]['cost'] if events else None,
        relative_drop=1-events[-1]['cost']/events[0]['cost'] if events else 0.,events=events)


def baseline(case,name,seed):
    out=RUN/'screen'/case['id']/('%s_s%s'%(name,seed))
    if (out/'summary.json').exists():
        return read(out/'summary.json')
    planner=read(RUN/'baseline_planner_configs.json')[name]
    ctx={k:v for k,v in case['scene'].items() if k not in ('name','free_volume')}
    ctx.update(objective='defaultPathLength',maxTime=.25)
    cfg=dict(experiment=dict(executable='learned_flit_comparison',context=NAME,planner=name,seed=seed,
        loadDefaultPlannerConfig=False),context={NAME:ctx},planner={name:planner},log={'level':'error'})
    write(out/'config.json',cfg)
    p=subprocess.run([str(BUILD/'bin/learned_flit_comparison'),'-c',str(out/'config.json')],cwd=BUILD,
        capture_output=True,text=True,timeout=45)
    (out/'check.log').write_text(p.stdout+p.stderr)
    if p.returncode:
        raise RuntimeError(p.stdout+p.stderr)
    r=json.loads(next(s[len('COMPARISON_RESULT '):] for s in p.stdout.splitlines() if s.startswith('COMPARISON_RESULT ')))
    write(out/'trace.json',r)
    report=dict(map=case['id'],planner=name,seed=seed,valid=r['valid'],**stats(r['events'],case['reference']['cost']))
    write(out/'summary.json',report)
    return report


def constant_model(B,K):
    path=RUN/'controls'/('B%s_K%s.model'%(B,K))
    if path.exists():
        return path
    model=dict(format='flit_explicit_tsk_v2',rule_order=[[i,j,k] for i in range(3) for j in range(3) for k in range(3)],controllers={})
    for kind,value,bounds in [('B',B,[20,200]),('K',K,[1,6])]:
        model['controllers'][kind]=dict(centers=[[.2,.5,.8]]*3,sigmas=[[.2]*3]*3,
            consequents=[value]*27,bounds=bounds,
            center_limits=[[[.05,.3],[.35,.65],[.7,.95]]]*3,width_limits=[.005,.45])
    write(path,model)
    write(Path(str(path)+'.json'),dict(kind='flit_explicit_fuzzy_ddpg_v2',inference_contract='fuzzy_rules_ddpg_v2',
        observation_version='flit_observation_v1',action_bounds={'B':[20,200],'K':[1,6]},
        version='v5_untrained_constant_diagnostic',table_sha256=sha(path),provenance='New constant TSK diagnostic, no learning, no historical checkpoint'))
    return path


def control(case,B,K,seed,initial=5):
    label='control_B%s_K%s_s%s'%(B,K,seed)
    if initial!=5:
        label='i%s_'%initial+label
    out=RUN/'screen'/case['id']/label
    if (out/'summary.json').exists():
        return read(out/'summary.json')
    cfg=dict(scene=copy.deepcopy(case['scene']),planner=dict(initialBatchSize=initial,
        numInitialCollisionChecks=15,radiusFactor=1.001,rgg_eta=1.001,enablePruning=True,
        initialSuboptimalityFactor=1.),mode='eval',seed=seed,trace=True,
        table=str(constant_model(B,K)),action_bounds={'K':[1,6]})
    cfg['scene']['maxTime']=.25
    out.mkdir(parents=True,exist_ok=True)
    context_file(cfg,out/'context.json');cfg['native_context_config']=str(out/'context.json')
    write(out/'request.json',cfg)
    p=subprocess.run([str(BASE/'build/pa2_worker')],input=json.dumps(cfg)+'\n',cwd=ROOT,
        capture_output=True,text=True,timeout=45)
    (out/'check.log').write_text(p.stderr)
    r=json.loads(p.stdout)
    if p.returncode or r['event']!='done':
        raise RuntimeError(p.stdout+p.stderr)
    write(out/'trace.json',r)
    report=dict(map=case['id'],planner='untrained_constant_FLIT',B=B,K=K,initial=initial,seed=seed,
        valid=r['valid'],B_calls_015=sum(e['kind']=='B' and e['time']<=.15 for e in r['trace']),
        **stats(r['solutions'],case['reference']['cost']))
    write(out/'summary.json',report)
    return report


def screen(seeds, ids=None):
    maps=read(RUN/'maps.json');rows=[];ranks=[]
    if ids:
        maps=[m for m in maps if m['id'] in ids]
    for case in maps:
        current=[]
        for seed in seeds:
            for name in PLANNERS:
                current.append(baseline(case,name,seed))
            for B,K in [(40,1.2),(100,2.),(180,4.5)]:
                current.append(control(case,B,K,seed))
        rows += current
        controls=[r for r in current if r['planner']=='untrained_constant_FLIT']
        baselines=[r for r in current if r['planner'] in PLANNERS]
        good=[r for r in controls if r['near_optimal_first'] and r['B_calls_015']>=3]
        opt=[r for r in baselines if r['planner']!='defaultRRTConnect' and r['relative_drop']>=.02]
        bad=[r for r in baselines if r['first_cost'] and r['first_cost']>case['reference']['cost']*1.10]
        rank=dict(map=case['id'],wide_short_ratio=case['wide_short_ratio'],good_control_runs=len(good),
            baseline_improving_runs=len(opt),baseline_long_first_runs=len(bad),
            control_first_cost_min=min((r['first_cost'] for r in controls if r['first_cost']),default=None),
            control_B_calls_max=max(r['B_calls_015'] for r in controls),
            score=4*len(good)+2*len(opt)+len(bad))
        ranks.append(rank)
        write(RUN/'screen_progress.json',dict(rows=rows,ranking=sorted(ranks,key=lambda r:r['score'],reverse=True)))
        print('SCREEN',json.dumps(rank),flush=True)
    write(RUN/('screen_'+str(seeds[0])+'_'+str(seeds[-1])+'.json'),dict(rows=rows,ranking=sorted(ranks,key=lambda r:r['score'],reverse=True)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--generate',action='store_true')
    p.add_argument('--screen',action='store_true');p.add_argument('--seeds',type=int,nargs='+',default=[150000])
    p.add_argument('--maps',nargs='+');a=p.parse_args()
    if a.generate:
        generate()
    if a.screen:
        screen(a.seeds,a.maps)
