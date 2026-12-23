"""Prepare fresh map-specific fuzzy-DDPG training after geometry feasibility."""
import shutil
from variant_search import *
from training.probe import context_file, Constant


def prepare(map_id,run_name,window):
    from training.v2.train import runtime,Agent,export
    from training.v2.rules import calibrate
    run=BASE/'runs'/run_name
    if (run/'prepared_config.json').exists():raise RuntimeError('Prepared training run already frozen')
    run.mkdir(parents=True,exist_ok=True)
    case=next(c for c in read(RUN/'maps.json') if c['id']==map_id)
    cfg=read(OLD/'prepared_config.json')
    cfg.update(version='pb2_variant_v6_'+map_id,seed=2026111809)
    cfg['scene']=copy.deepcopy(case['scene']);cfg['scene'].update(objective='PathLength',maxTime=.8)
    cfg['planner'].update(initialBatchSize=1,numInitialCollisionChecks=15,rgg_eta=1.001)
    cfg['reward'].update(reference_cost=case['reference_valid_clearance']['cost'],
        distance_lower_bound=math.dist(START,GOAL),
        reference_source='Map-specific visibility graph; positive clearance route checked using native OMPL')
    cfg['learning'].update(initial_action_prior={'B':130.,'K':1.2},initial_consequent_logit_spread=4.)
    cfg['learning']['prior_source']='Fresh actors/critics/replay with broad map-specific calibrated memberships; no policy weights loaded'
    cfg['experiment'].update(training_seed_start=970000,pilot_episodes=128,
        development_seeds=list(range(171000,171008)),independent_seeds=list(range(172000,172024)),
        demo_seed_candidates=list(range(160070,160102)),preferred_demo_seed=160070)
    cfg['demo_acceptance']=dict(window_seconds=window,
        near_cost_max=cfg['reward']['reference_cost']*1.05,near_deadline=min(.14,window*.7),
        flit_near_first_or_large_switch=True,flit_switch_min_drop=.15,flit_switch_min_spatial_separation=.10,
        B_distinct_min=3,B_span_min=30,B_clear_jumps_min=2,B_clear_jump_size=10,
        psi_span_min=.3,K_distinct_min=3,baseline_optimization_required=False,
        baseline_final_cost_min_ratio_to_flit=1.20,baseline_spatial_separation_min=.10,
        source='Latest user: FLIT gets the near route early, baselines may stay on long detours; window can be ~0.2 seconds')
    observations=[]
    for seed in range(170010,170013):
        for B,K in [(100,1.2),(180,1.5)]:
            c=copy.deepcopy(cfg);c['scene']['maxTime']=.4
            out=run/'calibration_probes'/('B%s_K%s_s%s'%(B,K,seed));out.mkdir(parents=True,exist_ok=True)
            ctx=context_file(c,out/'context.json')
            result=runtime.episode(c,seed,{'B':Constant(B),'K':Constant(K)},0,
                {'B_lookup_seconds':1e-6,'K_lookup_seconds':1e-6},out/'worker.log',ctx,False)
            assert result['valid']
            write(out/'trace.json',result);observations.append(result)
            print('CALIBRATION',seed,B,K,'B_calls',result['B_calls'],'first',result['solutions'][:1],flush=True)
    for kind in ['B','K']:
        cfg['actor']['calibration'][kind]=calibrate([e['observation'] for r in observations for e in r['trace'] if e['kind']==kind])
    cfg['actor']['calibration_source']='Actual new-map observations; calibration seeds170010..170012, separate from training/development/demo'
    ctx=context_file(cfg,run/'native_context.json')
    paths={'reference':case['reference_valid_clearance']['path'],**case.get('reserved_routes',{})}
    points=[p for path in paths.values() for p in path]
    motions=[(a,b) for path in paths.values() for a,b in zip(path,path[1:])]
    req=dict(scene=cfg['scene'],planner=cfg['planner'],mode='geometry',seed=170020,
        native_context_config=str(ctx),probe_states=points,probe_motions=motions)
    p=subprocess.run([str(BASE/'build/pa2_worker')],input=json.dumps(req)+'\n',capture_output=True,text=True,check=True)
    validation=json.loads(p.stdout);assert all(validation['states']) and all(validation['motions'])
    write(run/'reference_and_routes_native_validation.json',dict(paths=paths,validation=validation))
    shutil.copy2(RUN/'maps'/map_id/'context.json',run/'deployment_context.json')
    cfg['geometry_sha256']=sha(run/'deployment_context.json')
    write(run/'prepared_config.json',cfg)
    write(run/'map_selection.json',dict(map=case,screening_run=str(RUN),phase='selected_for_fresh_pilot_not_final_acceptance',
        reason='Complex scattered ProfileB; FLIT reaches the near route early with real B/K variation, while selected baseline GUI histories remain on long detours'))
    defaults={k:v for k,v in read(RUN/'planner_configs.json').items() if k!=FLIT}
    write(run/'baseline_planner_configs.json',defaults)
    agents={k:Agent(k,cfg,cfg['seed']+i) for i,k in enumerate(['B','K'])}
    untrained=run/'untrained_feasibility';write(untrained/'config.json',cfg)
    export(untrained,0,agents,cfg)
    write(run/'WORK_STATUS.json',dict(phase='prepared_for_fresh_pilot',training_started=False,
        window_seconds=window,map=map_id,final_visual_goal_completed=False))
    print('PREPARED',run,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--map',required=True);p.add_argument('--run',required=True)
    p.add_argument('--window',type=float,default=.2);a=p.parse_args();prepare(a.map,a.run,a.window)
