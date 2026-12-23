"""Sequential fixed-map PROFILE_B experiments, using real PDT comparison panels.

Each map is sampled once before performance diagnostics. Explicit rectangles
are the geometry contract; planner seeds never regenerate the map. Volume is
an independently seeded Monte Carlo estimate of the clipped obstacle union.
"""
import argparse
import copy
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch

from . import pc4, evaluation, native_evaluation, runtime, tables
from .common import BASE, BUILD, ROOT, config, digest, environment, panels, read, run_json, sha, timing_lock, write
from .training import agents_from, load_checkpoint, process_episode, save_checkpoint, same_learning_result

REVIEW = BASE/'review/profile_b_20261116'


def paths(d, version=1):
    return BASE/('runs/profile_b%d_ddpg_v%d' % (d,version))


def runtime_identity():
    files = list((BASE/'src').glob('*.py')) + list((BASE/'cpp').glob('*'))
    files += [BUILD/'paper_training_worker', native_evaluation.NATIVE,
              ROOT/'ompl/pdt/src/planning_contexts/src/ProfileB.cpp',
              ROOT/'ompl/pdt/src/factories/src/learned_flit.cpp']
    return {str(p.relative_to(ROOT)):sha(p) for p in files if p.is_file()}


def register(d, version=1, maximum=None, obstacles=None, horizon=None, start=None, goal=None):
    run = paths(d,version)
    if (run/'config.json').exists():
        return config(run/'config.json')
    cfg = read(BASE/'configs/pd16_fuzzy_ddpg_v1_selected.json')
    import os
    supplied = read(Path(os.environ['FLIT_SCENE_FILE']))
    scene = copy.deepcopy(supplied.get('scene', supplied))
    if scene['dimensions'] != d:
        raise ValueError('Incorrect planning dimension')
    if horizon is not None:
        scene['maxTime'] = horizon
    cfg.update(version='pb%d_fuzzy_ddpg_v1'%d,status='fresh_PROFILE_B_registered',scene=scene,
        standalone_handoff='ddpg_training_md/PROFILE_B_train.md',current_scope='PROFILE_B%d_fixed_map_training'%d)
    cfg['planner'].update(initialBatchSize=50,numInitialCollisionChecks=63)
    cfg['features'].update(gaussian_centers=[[0,.5,1]]*3,gaussian_sigma=[[.25]]*3)
    cfg['reward'].update(budget_seconds=scene['maxTime'],distance_lower_bound=math.dist(scene['start'],scene['goal']))
    cfg['learning'].update(discount_budget_seconds=scene['maxTime'],
        minimum_replay_by_controller={'B':64,'K':512},actor_warmup_updates_each={'B':64,'K':256})
    cfg['experiment'].update(training_episodes_max=512,development_seeds=32,independent_test_seeds=100)
    cfg['benchmark_target'].update(target_is_reference_only=True,origin='PROFILE_B lead FIT/EIT; 40 percent reference only')
    cfg['training_revision']={'version':'profile_b_fixed_map_v1','fresh_run_required':True,
        'inherit_historical_weights_or_replay':False,'framework':'PROFILE_D mature DDPG framework; broad PROFILE_B fuzzification and shorter B critic warmup'}
    cfg.pop('execution_revision',None)
    cfg['deployment'].update(export_cpu_threads=2,export_linearized_conv=True)
    run.mkdir(parents=True,exist_ok=True)
    write(run/'config.json',cfg)
    cfg = config(run/'config.json')
    seeds = panels(cfg,2026111800+d+100*version)
    write(run/'seeds.json',seeds)
    write(run/'protocol.json',{'diagnostic_root':2026111900+d,'development_root':2026112000+d,
        'test_root':seeds['test'][0],'budget_root':seeds['test'][3],'control_root':seeds['test'][1],
        'selection_locked_before_test':True,'map_is_fixed':True,
        'acceptance':{'mean_gain_each_at_least':0.2,'faster_quantiles_each_at_least':6,
            'success_rate_at_least':.95,'terminal_cost_regression_at_most':.05},
        '40_percent_is_reference_only':True})
    print('REGISTERED PROFILE_B',d,'volume',volume,'SE',scene['map_contract']['volume_standard_error'],flush=True)
    return cfg


def geometry_test(cfg,run):
    scene = cfg['scene']; d=scene['dimensions']
    points = [scene['start'],scene['goal']]+np.random.default_rng(916+d).uniform(-.5,.5,(256,d)).tolist()
    # Face/inside/outside probes exercise inclusive obstacle boundaries too.
    r=scene['fixedObstacles'][0]; c=np.asarray(r['center']); w=np.asarray(r['widths'])
    points += [c.tolist()]
    for offset in (0.,-1e-9,1e-9):
        p=c.copy(); p[0]+=w[0]/2+offset
        if np.all(np.abs(p)<=.5): points.append(p.tolist())
    expected=[]
    for p in points:
        expected.append(not any(np.all((np.asarray(p)>=np.asarray(r['center'])-np.asarray(r['widths'])/2-np.finfo(float).eps) &
                                       (np.asarray(p)<=np.asarray(r['center'])+np.asarray(r['widths'])/2+np.finfo(float).eps))
                                for r in scene['fixedObstacles']))
    req=dict(scene=scene,planner=cfg['planner'],mode='geometry',seed=1,
        native_context_config=str(run/'native_context.json'),probe_states=points,
        probe_motions=[[scene['start'],scene['goal']]])
    first=run_json([BUILD/'paper_training_worker'],req)
    req['seed']=1234567
    second=run_json([BUILD/'paper_training_worker'],req)
    if first != second or first['states'] != expected:
        raise RuntimeError('PROFILE_B native/Python geometry or map RNG consistency failure')
    write(run/'preflight/geometry.json',{'request':req,'result':first,'python_expected':expected,'two_planner_seeds_equal':True})


def budget_test(cfg,frozen,table,directory):
    results=[]
    for label,horizon in [('training',cfg['scene']['maxTime']),('double',cfg['scene']['maxTime']*2),('short',cfg['scene']['maxTime']/2),('mismatch',cfg['scene']['maxTime'])]:
        request=copy.deepcopy(frozen['source']);request['planner']=copy.deepcopy(frozen['planners'])
        request['planner']['default_FLITSTAR']['tensorFile']=str(table)
        request['experiment'].update(executable='any',planners=['default_FLITSTAR'])
        for kind in ('Context','Planner','Objective','Report'):request['experiment']['loadDefault'+kind+'Config']=False
        scene=request['context'][cfg['scene']['name']];scene['maxTime']=horizon
        if label=='mismatch': scene['fixedObstacles'][0]['widths'][0]*=.999
        path=directory/(label+'.json');write(path,request)
        proc=subprocess.run([str(ROOT/'ompl/pdt/build-fuzzy/bin/learned_flit_budget_check'),'-c',str(path)],
            cwd=ROOT,env=environment(),capture_output=True,text=True,timeout=60)
        (directory/(label+'.log')).write_text(proc.stdout+proc.stderr)
        if label=='mismatch':
            if proc.returncode==0 or 'mismatch: fixedObstacles' not in proc.stdout+proc.stderr:
                raise RuntimeError('PROFILE_B geometry mismatch was not rejected')
        elif proc.returncode or 'BUDGET_VALIDATED' not in proc.stdout: raise RuntimeError('PROFILE_B budget validation failed')
        results.append({'label':label,'horizon':horizon,'returncode':proc.returncode})
    return results


def screen(d,version=1,**kwargs):
    cfg=register(d,version,**kwargs);run=paths(d,version);proto=read(run/'protocol.json')
    if (run/'screen/selected.json').exists():return
    records=[]
    with timing_lock():
        for batch,checks in ((20,63),(50,63),(100,63),(50,15)):
            var=copy.deepcopy(cfg);var['planner'].update(initialBatchSize=batch,numInitialCollisionChecks=checks)
            directory=run/'screen'/('B%d_C%d'%(batch,checks));table=directory/'fixed.bin'
            if not table.exists():tables.constant(table,var,(110,8))
            result=pc4.native_panel(var,evaluation.freeze_benchmark(var),table,directory/'panel',
                proto['diagnostic_root'],12)
            records.append({'planner':var['planner'],'metrics':result,'rank':list(pc4.rank(result))})
        best=max(records,key=lambda x:tuple(x['rank']))
        write(run/'screen/selected.json',{'planner':best['planner'],'records':records})
        print('SCREEN SELECTED',d,best['planner'],'CURVES',pc4.curves(best['metrics'],cfg),flush=True)


def prepare(d,version=1):
    run=paths(d,version)
    if (run/'manifest.json').exists():return
    cfg=read(run/'config.json');cfg['planner']=read(run/'screen/selected.json')['planner']
    write(run/'selected_config.json',cfg,replace=(run/'selected_config.json').exists())
    cfg=config(run/'selected_config.json');seeds=read(run/'seeds.json')
    frozen=evaluation.freeze_benchmark(cfg)
    for name,value in [('benchmark_snapshot.json',frozen),('native_context.json',frozen['source'])]:
        if not (run/name).exists():write(run/name,value)
    with timing_lock():
        agents=agents_from(cfg,seeds)
        table=run/'exports/ep000000.bin'
        if not table.exists():
            print('PROFILE_B EXPORT',d,0,flush=True);tables.export(table,agents,cfg,0)
        validation=tables.validate(table,agents,cfg)
        calibration=run_json([BUILD/'paper_training_worker','--calibrate',table])
        calibration.update(worker_sha256=sha(BUILD/'paper_training_worker'))
        if not (run/'calibration.json').exists():write(run/'calibration.json',calibration)
        else:calibration=read(run/'calibration.json')
        if not (run/'preflight/geometry.json').exists():geometry_test(cfg,run)
        smoke=[];actual=[]
        isolated=panels(cfg,seeds['master']+12345);a=agents_from(cfg,isolated)
        for i in range(4):
            path=run/('preflight/smoke%d.json'%i)
            if path.exists():result=read(path)
            else:
                result=runtime.episode(cfg,isolated['training'][i],a,1,calibration,
                    run/('preflight/smoke%d.log'%i),run/'native_context.json',explore=i in (1,2));write(path,result)
            smoke.append(pc4.check_episode(result,cfg));actual += [r['observation'] for r in result['trace']]
        if not all(sum(x['successful_intervals'][k] for x in smoke)>0 for k in ('B','K')):
            raise RuntimeError('PROFILE_B smoke lacks successful action intervals')
        actual_validation=tables.validate(table,agents,cfg,actual)
        save_checkpoint(run/'checkpoints/ep000000.pt',0,agents,cfg,seeds)
        restored=agents_from(cfg,seeds);load_checkpoint(run/'checkpoints/ep000000.pt',restored,cfg,seeds)
        for k in agents:pc4.assert_checkpoint_equal(agents[k].checkpoint(),restored[k].checkpoint())
        checks=budget_test(cfg,frozen,table,run/'preflight/budgets')
        fixed=run/'exports/fixed110_8.bin'
        if not fixed.exists():tables.constant(fixed,cfg,(110,8))
        ids=runtime_identity()
        for path in ids:
            if Path(path).suffix in ('.py','.cpp','.h','.inc'):
                dest=run/'source_snapshot'/path;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/path,dest)
        write(run/'manifest.json',{'identity':ids,'config_sha256':digest(cfg),'fresh_initialization':True,
            'smoke_not_in_replay':True,'smoke':smoke,'uniform_validation':validation,
            'actual_validation':actual_validation,'budget_checks':checks,'checkpoint_roundtrip':True})
        review(run,cfg,agents,0)
        print('PROFILE_B PREFLIGHT PASSED',d,smoke,flush=True)


def review(run,cfg,agents,ep):
    path=run/('candidates/ep%06d.json'%ep)
    if path.exists():return read(path)
    table=run/('exports/ep%06d.bin'%ep)
    if not table.exists():
        print('PROFILE_B EXPORT',cfg['scene']['dimensions'],ep,flush=True);tables.export(table,agents,cfg,ep)
    validation=tables.validate(table,agents,cfg)
    observations=[]
    for p in reversed(sorted((run/'episodes').glob('ep*.json'))):
        observations += [r['observation'] for r in read(p)['result']['trace']]
        if len(observations)>=20000:break
    actual=tables.validate(table,agents,cfg,observations[:20000])
    metrics=pc4.native_panel(cfg,read(run/'benchmark_snapshot.json'),table,
        run/('development/ep%06d'%ep),read(run/'protocol.json')['development_root'],32)
    health={k:pc4.diagnostic_health(a) if a.replay.size else {} for k,a in agents.items()}
    result={'episode':ep,'table':str(table),'metrics':metrics,'curves':pc4.curves(metrics,cfg),
        'validation':validation,'actual_validation':actual,'health':health,
        'updates':{k:a.updates for k,a in agents.items()},
        'actor_updates':{k:max(0,a.updates-cfg['learning']['actor_warmup_updates_each'][k]) for k,a in agents.items()}}
    write(path,result);print('PROFILE_B REVIEW',cfg['scene']['dimensions'],ep,result['curves'],'actor_updates',result['actor_updates'],flush=True)
    return result


def train(d,version=1,until=256):
    run=paths(d,version);cfg=config(run/'selected_config.json');seeds=read(run/'seeds.json')
    if runtime_identity()!=read(run/'manifest.json')['identity']:raise RuntimeError('PROFILE_B runtime changed since preflight')
    if (run/'selected.json').exists():raise RuntimeError('Selection sealed; use a new run')
    with timing_lock():
        agents=agents_from(cfg,seeds)
        start=load_checkpoint(sorted((run/'checkpoints').glob('ep*.pt'))[-1],agents,cfg,seeds)
        calibration=read(run/'calibration.json')
        for ep in range(start+1,until+1):
            p=run/('episodes/ep%06d.json'%ep)
            if p.exists():
                saved=read(p);result=saved['result']
                for k,a in agents.items():a.explore.bit_generator.state=saved['exploration_after'][k]['rng'];a.z=saved['exploration_after'][k]['z']
            else:
                result=runtime.episode(cfg,seeds['training'][ep-1],agents,ep,calibration,
                    run/('stderr/ep%06d.log'%ep),run/'native_context.json')
                write(p,{'result':result,'exploration_after':{k:{'rng':a.explore.bit_generator.state,'z':a.z} for k,a in agents.items()}})
            if not result['valid']:raise RuntimeError('Invalid PROFILE_B path')
            learning=process_episode(agents,result,ep,cfg);p=run/('learning/ep%06d.json'%ep)
            if p.exists():
                if not same_learning_result(read(p),learning):raise RuntimeError('Recovered PROFILE_B update differs')
            else:write(p,learning)
            if ep%16==0 or ep==1:print('PROFILE_B EPISODE',d,ep,'J',round(learning['J'],4),'replay',{k:a.replay.size for k,a in agents.items()},'updates',{k:a.updates for k,a in agents.items()},flush=True)
            if ep%64==0:
                save_checkpoint(run/('checkpoints/ep%06d.pt'%ep),ep,agents,cfg,seeds)
                if ep>=192:review(run,cfg,agents,ep)
        print('PROFILE_B STAGE COMPLETE',d,until,flush=True)


def accepted(metrics,cfg):
    n=len(metrics['FLIT']['runs']);flit=metrics['FLIT'];reasons=[]
    if flit['successes']/n<.95:reasons.append('FLIT success below 95%')
    for k in ('FIT','EIT'):
        gain=metrics['comparison'][k]
        if gain['mean_time_reduction'] is None or gain['mean_time_reduction']<.2 or gain['faster_positions']<6:reasons.append('first-solution advantage below 20% or fewer than six faster quantiles over '+k)
        if flit['successes']<metrics[k]['successes']-2:reasons.append('terminal success regression against '+k)
        if flit['final_cost_median'] is None or (metrics[k]['final_cost_median'] is not None and flit['final_cost_median']>metrics[k]['final_cost_median']*1.05):reasons.append('terminal cost regression against '+k)
    return {'passed':not reasons,'reasons':reasons}


def finish(d,version=1):
    run=paths(d,version);cfg=config(run/'selected_config.json');proto=read(run/'protocol.json')
    if runtime_identity()!=read(run/'manifest.json')['identity']:raise RuntimeError('PROFILE_B identity changed')
    with timing_lock():
        if (run/'selected.json').exists():selected=read(run/'selected.json')
        else:
            candidates=[read(p) for p in (run/'candidates').glob('ep*.json')]
            candidates=[c for c in candidates if all(c['actor_updates'].values())]
            if not candidates:raise RuntimeError('No PROFILE_B model with both actors trained')
            remaining=[c for c in candidates if not any(o is not c and evaluation.dominates(o['metrics']['FLIT'],c['metrics']['FLIT'],cfg['scene']['maxTime']) for o in candidates)]
            selected=max(remaining,key=lambda c:pc4.rank(c['metrics']))
            decision=accepted(selected['metrics'],cfg)
            if not decision['passed']:raise RuntimeError('PROFILE_B development does not meet requirements: '+str(decision))
            write(run/'selected.json',selected)
            write(run/'test_plan.json',{'test_root':proto['test_root'],'runs_each':100,'locked_before_test':True,
                'selected_episode':selected['episode'],'table_sha256':sha(selected['table'])})
        frozen=read(run/'benchmark_snapshot.json')
        metrics=pc4.native_panel(cfg,frozen,selected['table'],run/'independent_test/selected',proto['test_root'],100)
        controls={}
        # Keep the identical planner list/order and root: controls substitute
        # only the FLIT table and retain all comparator data as separate panels.
        for label,table in [('ep0',run/'exports/ep000000.bin'),('fixed110_8',run/'exports/fixed110_8.bin')]:
            controls[label]=pc4.curves(pc4.native_panel(cfg,frozen,table,run/('independent_test/'+label),proto['test_root'],100),cfg)
        extended=copy.deepcopy(cfg);extended['scene']['maxTime']*=2
        # Deployment metadata stays immutable; only the evaluation horizon changes.
        longer=copy.deepcopy(frozen);longer['source']['context'][cfg['scene']['name']]['maxTime']=extended['scene']['maxTime']
        budget=native_evaluation.evaluate(extended,longer,selected['table'],run/'independent_test/double_budget',proto['budget_root'],32)
        decision=accepted(metrics,cfg)
        result={'status':'trained_locked_independently_tested','selected_episode':selected['episode'],
            'table':selected['table'],'test':pc4.curves(metrics,cfg),'controls':controls,
            'double_budget':pc4.curves(budget,extended),'acceptance':decision,
            'final_visual_acceptance':'pending_user_benchmark','fixed_map_only':True}
        if not (run/'complete.json').exists():write(run/'complete.json',result)
        write(run/'deployment_context.json',{'context':{cfg['scene']['name']:frozen['source']['context'][cfg['scene']['name']]}},replace=(run/'deployment_context.json').exists())
        print('PROFILE_B COMPLETE',d,result,flush=True)
        if not decision['passed']:raise RuntimeError('Independent PROFILE_B test missed requirements; retained without reselection')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['screen','prepare','train','finish'])
    parser.add_argument('dimension',type=int,choices=[4,8,16]);parser.add_argument('--version',type=int,default=1)
    parser.add_argument('--until',type=int,default=256);parser.add_argument('--maximum',type=float)
    parser.add_argument('--obstacles',type=int);parser.add_argument('--horizon',type=float)
    parser.add_argument('--start',type=float);parser.add_argument('--goal',type=float)
    args=parser.parse_args()
    if args.command=='screen':screen(args.dimension,args.version,maximum=args.maximum,obstacles=args.obstacles,horizon=args.horizon,start=args.start,goal=args.goal)
    elif args.command=='prepare':prepare(args.dimension,args.version)
    elif args.command=='train':train(args.dimension,args.version,args.until)
    else:finish(args.dimension,args.version)
