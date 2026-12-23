"""Freeze a PROFILE_D geometry and calibrate fresh fuzzy-DDPG for first-path quality."""
import argparse,copy,json,math,shutil,subprocess
from pathlib import Path
import profile_d_rank as g
from training.probe import context_file,Constant
from training.v2.train import runtime,Agent,export
from training.v2.rules import calibrate

def prepare(map_id,seed,run_name=None):
    g.setup();run=g.BASE/'runs'/(run_name or ('pd2_firstcost_v3_'+map_id+'_train'))
    if (run/'prepared_config.json').exists():raise RuntimeError('Training geometry already frozen')
    case=g.read(g.RUN/'maps'/map_id/'map.json');cfg=g.read(g.BASE/'runs/pa2_v3_n05_train/prepared_config.json')
    cfg.update(version='pd2_firstcost_v3_'+map_id,seed=2026112301)
    cfg['scene']=copy.deepcopy(case['scene']);cfg['scene'].update(objective='PathLength',maxTime=.6)
    cfg['planner'].update(initialBatchSize=1,initialSuboptimalityFactor=1.0)
    cfg['reward'].update(budget_seconds=.6,distance_lower_bound=math.dist(cfg['scene']['start'],cfg['scene']['goal']),reference_cost=case['reference']['cost'],reference_source='Positive-clearance PROFILE_D visibility graph; checked using native geometry',success_impulse=.2,first_solution_quality_weight=5.,quality_sharpness=12.,quality_gain_weight=.2,target_impulse=.2,quality_time_weight=.1,terminal_quality_weight=.05)
    cfg['learning'].update(discount_budget_seconds=.10,initial_action_prior={'B':150.,'K':3.5},initial_consequent_logit_spread=3.)
    cfg['experiment'].update(training_seed_start=243000,preferred_demo_seed=seed,development_seeds=list(range(242000,242008)),independent_seeds=list(range(244000,244016)),demo_seed_candidates=list(range(241000,241064)),selection='Valid trained checkpoint on separate development seeds, early first-path-quality score; actual four-planner GUI joint acceptance separately',min_development_successes=6)
    cfg['demo_acceptance']=dict(window_seconds=.3,first_solution_time_order=['FLIT','FIT','EIT','RRTC'],flit_first_cost_strictly_less_than_all_solved_baseline_first_costs=True,never_use_later_flit_cost_as_first=True,B_distinct_min=3,B_span_min=30,psi_span_min=.3,K_distinct_min=3)
    observations=[]
    for seed_cal in range(240010,240013):
      for B,K in [(100,3.),(180,5.)]:
        c=copy.deepcopy(cfg);c['scene']['maxTime']=.35
        out=run/'calibration_probes'/('B%s_K%s_s%s'%(B,K,seed_cal));out.mkdir(parents=True,exist_ok=True)
        result=runtime.episode(c,seed_cal,{'B':Constant(B),'K':Constant(K)},0,{'B_lookup_seconds':1e-6,'K_lookup_seconds':1e-6},out/'worker.log',context_file(c,out/'context.json'),False)
        assert result['valid'];g.write(out/'trace.json',result);observations.append(result)
        print('CALIBRATION',seed_cal,B,K,result['solutions'][:1],flush=True)
    for kind in ['B','K']:cfg['actor']['calibration'][kind]=calibrate([e['observation'] for r in observations for e in r['trace'] if e['kind']==kind])
    cfg['actor']['calibration_source']='Fresh PROFILE_D map observations from independent calibration seeds 240010..240012'
    ctx=context_file(cfg,run/'native_context.json');path=case['reference']['path']
    req=dict(scene=cfg['scene'],planner=cfg['planner'],mode='geometry',seed=240020,native_context_config=str(ctx),probe_states=path,probe_motions=list(zip(path,path[1:]))+[[path[0],path[-1]]])
    val=json.loads(subprocess.run([str(g.BASE/'build/pa2_worker')],input=json.dumps(req)+'\n',capture_output=True,text=True,check=True).stdout)
    assert all(val['states']) and all(val['motions'][:-1]) and not val['motions'][-1]
    g.write(run/'geometry_validation.json',dict(reference=case['reference'],validation=val))
    shutil.copy2(g.RUN/'maps'/map_id/'context.json',run/'deployment_context.json');cfg['geometry_sha256']=g.sha(run/'deployment_context.json')
    g.write(run/'prepared_config.json',cfg);g.write(run/'map_selection.json',dict(map=case,seed=seed,screening=str(g.RUN),role='Frozen before fresh training; selected demonstration, not an unbiased benchmark'))
    agents={k:Agent(k,cfg,cfg['seed']+i) for i,k in enumerate(['B','K'])};untrained=run/'untrained_feasibility';g.write(untrained/'config.json',cfg);export(untrained,0,agents,cfg)
    g.write(run/'WORK_STATUS.json',dict(phase='prepared',training_started=False,first_cost_required=True));print('PREPARED',run,flush=True)
    chosen=g.read(g.RUN/'geometry_candidate.json');chosen['training_run']=str(run);g.write(g.RUN/'geometry_candidate.json',chosen)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--map',required=True);p.add_argument('--seed',required=True,type=int);p.add_argument('--run');a=p.parse_args();prepare(a.map,a.seed,a.run)
