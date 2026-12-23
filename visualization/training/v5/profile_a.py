"""PA2 map screening using actual visualizer traces; isolated from PROFILE_B delivery.

Frozen PROFILE_B weights are only a transfer feasibility probe. New PROFILE_A training uses
fresh actors, critics and replay, with calibration on the selected PROFILE_A geometry.
"""
import argparse
import copy
import math
import shutil
import subprocess
import json
import variant_search as ds
from map_search import BASE, ROOT, BUILD, read, write, sha

RUN = BASE/'runs/pa2_v3_screen'
TRAIN = BASE/'runs/pa2_v3_n05_train'
NAME = 'profileA2D'
FLIT = ds.FLIT
PROFILE_B = BASE/'runs/pb2_variant_v6_r093_pilot1'


def setup():
    ds.RUN = RUN
    ds.NAME = NAME
    ds.MODEL = ROOT/'models/rules/flit_fe14ef6e.model'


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


def probe(case,planner,seed,panel='screen',window=.25,model=None,repeat=None,options=None):
    return ds.probe(case,planner,seed,options=options,panel=panel,window=window,model=model,repeat=repeat)


def transfer_policy(case, source, label):
    target=RUN/'transfer_feasibility'/case['id']/(label+'.model')
    if not target.exists():
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
        meta=read(source.with_suffix(source.suffix+'.json'))
        meta['source_training_scene']=meta['scene']
        meta['scene']=copy.deepcopy(case['scene']);meta['scene']['objective']='PathLength'
        meta['source_geometry_sha256']=meta.get('geometry_sha256')
        meta['geometry_sha256']=sha(RUN/'maps'/case['id']/'context.json')
        meta['provenance']=dict(source_model=str(source),unchanged_policy_weights=True,
            trained_on_this_map=False,role='Explicit geometry transfer feasibility only')
        write(target.with_suffix(target.suffix+'.json'),meta)
    assert sha(target)==sha(source)
    return target


def screen(start=0,end=18):
    rows=[]
    for case in read(RUN/'maps.json')[start:end]:
        for seed in range(221000,221004):
            flit=probe(case,FLIT,seed)
            if not flit['valid']:
                print('REJECT',case['id'],seed,flit.get('error','')[-120:],flush=True)
                continue
            # Avoid spending baseline time on transfer policies that cannot find a quick solution.
            if flit['first_time'] is None or flit['first_time']>.12:
                print('SKIP',case['id'],seed,flit['first_time'],flush=True)
                continue
            baseline=[probe(case,p,seed) for p in ds.PLANNERS[1:]]
            first=[r['first_time'] if r.get('first_time') is not None else .25 for r in baseline]
            row=dict(map=case['id'],seed=seed,flit=flit,baselines=baseline,
                ratio=min(first)/max(flit['first_time'],1e-6),gap=min(first)-flit['first_time'])
            rows.append(row)
            write(RUN/'ranking.json',sorted(rows,key=lambda x:x['gap'],reverse=True))
            print('SCREEN',case['id'],seed,'first',round(flit['first_time'],5),first,
                  'B',flit['B_span'],'psi',round(flit['psi_span'],2),'gap',round(row['gap'],4),flush=True)


def prepare(map_id,seed):
    from training.probe import context_file,Constant
    from training.v2.train import runtime,Agent,export
    from training.v2.rules import calibrate
    if (TRAIN/'prepared_config.json').exists():
        raise RuntimeError('Training geometry already frozen')
    case=read(RUN/'maps'/map_id/'map.json')
    cfg=read(PROFILE_B/'prepared_config.json')
    cfg.update(version='pa2_v3_'+map_id,seed=2026112201)
    cfg['scene']=copy.deepcopy(case['scene'])
    cfg['scene'].update(objective='PathLength',maxTime=.6)
    cfg['planner'].update(initialBatchSize=1,initialSuboptimalityFactor=1.0)
    cfg['reward'].update(budget_seconds=.6,reference_cost=case['reference']['cost'],
        distance_lower_bound=math.dist(cfg['scene']['start'],cfg['scene']['goal']),
        reference_source='Positive clearance with native motion validation',
        success_impulse=4.,first_solution_quality_weight=1.,quality_sharpness=5.)
    cfg['experiment'].update(training_seed_start=1220000,preferred_demo_seed=seed,
        development_seeds=list(range(222000,222008)),independent_seeds=list(range(223000,223016)),
        demo_seed_candidates=list(range(221000,221032)),min_development_successes=6,
        selection='Valid trained checkpoint; first-solution reward on eight development seeds; actual GUI demonstration checked separately')
    cfg['demo_acceptance']=dict(window_seconds=.25,first_solution_deadline=.10,
        baseline_delay_min=.05,baseline_first_time_ratio_min=2.,
        B_distinct_min=3,B_span_min=30,psi_span_min=.3,K_distinct_min=3,
        no_baseline_solution_allowed=True,no_baseline_quality_improvement_required=True)
    observations=[]
    for s in range(220010,220013):
        for B,K in [(100,1.2),(180,1.5)]:
            c=copy.deepcopy(cfg);c['scene']['maxTime']=.35
            out=TRAIN/'calibration_probes'/('B%s_K%s_s%s'%(B,K,s));out.mkdir(parents=True,exist_ok=True)
            result=runtime.episode(c,s,{'B':Constant(B),'K':Constant(K)},0,
                {'B_lookup_seconds':1e-6,'K_lookup_seconds':1e-6},out/'worker.log',context_file(c,out/'context.json'),False)
            assert result['valid']
            write(out/'trace.json',result);observations.append(result)
            print('CALIBRATION',s,B,K,'first',result['solutions'][:1],flush=True)
    for kind in ['B','K']:
        cfg['actor']['calibration'][kind]=calibrate([e['observation'] for r in observations for e in r['trace'] if e['kind']==kind])
    cfg['actor']['calibration_source']='Selected PROFILE_A map; separate seeds 220010..220012'
    ctx=context_file(cfg,TRAIN/'native_context.json')
    path=case['reference']['path']
    req=dict(scene=cfg['scene'],planner=cfg['planner'],mode='geometry',seed=220020,
        native_context_config=str(ctx),probe_states=path,probe_motions=list(zip(path,path[1:]))+[[path[0],path[-1]]])
    validation=json.loads(subprocess.run([str(BASE/'build/pa2_worker')],input=json.dumps(req)+'\n',capture_output=True,text=True,check=True).stdout)
    assert all(validation['states']) and all(validation['motions'][:-1]) and not validation['motions'][-1]
    write(TRAIN/'geometry_validation.json',dict(reference=case['reference'],validation=validation))
    shutil.copy2(RUN/'maps'/map_id/'context.json',TRAIN/'deployment_context.json')
    cfg['geometry_sha256']=sha(TRAIN/'deployment_context.json')
    write(TRAIN/'prepared_config.json',cfg)
    write(TRAIN/'map_selection.json',dict(map=case,screening=str(RUN),demo_seed=seed,
        role='Frozen before training; demonstration selection, not an unbiased benchmark'))
    agents={k:Agent(k,cfg,cfg['seed']+i) for i,k in enumerate(['B','K'])}
    untrained=TRAIN/'untrained_feasibility';write(untrained/'config.json',cfg)
    export(untrained,0,agents,cfg)
    write(TRAIN/'WORK_STATUS.json',dict(phase='prepared',map=map_id,training_started=False))
    print('PREPARED',TRAIN,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['generate','screen','prepare'])
    p.add_argument('--start',type=int,default=0);p.add_argument('--end',type=int,default=18)
    p.add_argument('--map');p.add_argument('--seed',type=int,default=221000)
    a=p.parse_args();setup();generate()
    if a.action=='screen':screen(a.start,a.end)
    if a.action=='prepare':prepare(a.map,a.seed)
