"""Freeze one candidate and calibrate fresh actors from real observations."""
import argparse
import copy
import json
import math
import subprocess
import sys
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]; ROOT=BASE.parents[1]
sys.path[:0]=[str(BASE.parent),str(ROOT),str(Path(__file__).parent)]
from map_search import RUN,read,write,sha
from training.probe import context_file,Constant
from training.v2.train import runtime,Agent,export
from training.v2.rules import calibrate


def prepare(map_id,run_name):
    run=BASE/'runs'/run_name
    if (run/'prepared_config.json').exists():
        raise RuntimeError('Prepared run already frozen')
    run.mkdir(parents=True,exist_ok=True)
    case=read(RUN/'maps'/map_id/'map.json')
    cfg=read(BASE/'runs/pb2_rules_v4_probe5/prepared_config.json')
    cfg.update(version='pb2_multiroute_v5_'+map_id,seed=2026111809)
    cfg['scene']=copy.deepcopy(case['scene']); cfg['scene']['maxTime']=.8
    cfg['planner'].update(initialBatchSize=1,numInitialCollisionChecks=15,rgg_eta=1.001)
    cfg['reward'].update(reference_cost=case['reference_valid_clearance']['cost'],
        reference_source='Visibility graph on the union of axis-aligned rectangles; positive-clearance path checked with native OMPL; lower/upper bound in map_selection.json',
        distance_lower_bound=math.dist(cfg['scene']['start'],cfg['scene']['goal']))
    cfg['learning'].update(initial_action_prior={'B':180.,'K':1.3},initial_consequent_logit_spread=2.5)
    cfg['learning']['prior_source']='New-map constant-control probes: large early B improves first-solution quality. Fresh random actors, critics and replay.'
    cfg['experiment'].update(training_seed_start=900000,development_seeds=list(range(151000,151008)),
        independent_seeds=list(range(152000,152024)),demo_seed_candidates=list(range(153000,153064)),
        preferred_demo_seed=153000,pilot_episodes=192)
    cfg['demo_acceptance']=read(RUN/'acceptance.json')['numeric_gates']
    cfg['demo_acceptance']['first_cost_max']=1.05*cfg['reward']['reference_cost']
    # Map selection and calibration seeds are separate from training/evaluation.
    probes=[]
    for seed in range(150010,150014):
        for B,K in [(100,2.),(180,1.3)]:
            c=copy.deepcopy(cfg);c['scene']['maxTime']=.4
            folder=run/'calibration_probes'/('B%s_K%s_s%s'%(B,K,seed));folder.mkdir(parents=True,exist_ok=True)
            ctx=context_file(c,folder/'context.json')
            r=runtime.episode(c,seed,{'B':Constant(B),'K':Constant(K)},0,
                {'B_lookup_seconds':1e-6,'K_lookup_seconds':1e-6},folder/'worker.log',ctx,False)
            assert r['valid']
            write(folder/'trace.json',r);probes.append(r)
            print('CALIBRATE',map_id,seed,B,K,'B_calls',r['B_calls'],'first',r['solutions'][:1],flush=True)
    for kind in ['B','K']:
        cfg['actor']['calibration'][kind]=calibrate([e['observation'] for r in probes for e in r['trace'] if e['kind']==kind])
    cfg['actor']['calibration_source']='Fresh map-specific actual observations, seeds150010..150013, constant diagnostic controls; G/L/I definitions unchanged'
    ctx=context_file(cfg,run/'native_context.json')
    path=case['reference_valid_clearance']['path']
    request=dict(scene=cfg['scene'],planner=cfg['planner'],mode='geometry',seed=150020,
        native_context_config=str(ctx),probe_states=path,probe_motions=list(zip(path,path[1:])))
    result=subprocess.run([str(BASE/'build/pa2_worker')],input=json.dumps(request)+'\n',capture_output=True,text=True,check=True)
    validity=json.loads(result.stdout)
    assert all(validity['states']) and all(validity['motions'])
    write(run/'reference_native_validation.json',validity)
    scene={k:v for k,v in cfg['scene'].items() if k not in ('name','free_volume')};scene['objective']='defaultPathLength'
    write(run/'deployment_context.json',{'context':{cfg['scene']['name']:scene}})
    cfg['geometry_sha256']=sha(run/'deployment_context.json')
    write(run/'map_selection.json',dict(candidate=case,phase='pilot_candidate_not_final_visual_acceptance',
        reason='Among 24 maps and six focused multi-seed cases, m009 gives repeatable near-optimal first paths with large B and multiple B opportunities; default baselines exhibit longer first routes and real optimization.',
        native_reference_validated=True,reference_interval=[case['reference']['cost'],case['reference_valid_clearance']['cost']]))
    write(run/'prepared_config.json',cfg)
    write(run/'baseline_planner_configs.json',read(RUN/'baseline_planner_configs.json'))
    # Checkpoint zero is explicitly an untrained feasibility probe.
    agents={k:Agent(k,cfg,cfg['seed']+i) for i,k in enumerate(['B','K'])}
    untrained=run/'untrained_feasibility';write(untrained/'config.json',cfg)
    path=export(untrained,0,agents,cfg)
    meta=read(Path(str(path)+'.json'))
    meta.update(provenance='Fresh random initialization, zero actor updates; feasibility only, not a trained checkpoint')
    write(Path(str(path)+'.json'),meta)
    write(run/'WORK_STATUS.json',dict(phase='prepared_untrained_candidate',training_started=False,
        final_visual_goal_completed=False,map=map_id,old_demo_preserved=True))
    print('PREPARED',run,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--map',required=True);p.add_argument('--run',required=True)
    a=p.parse_args();prepare(a.map,a.run)
