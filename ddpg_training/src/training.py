"""Bounded 4096-episode training, crash recovery and native checkpoint selection."""
import copy
import datetime
import json
import os
from pathlib import Path
import platform
import random
import secrets
import traceback
import time

import numpy as np
import torch

from .agent import Agent
from . import evaluation, objective, runtime, tables
from .common import BASE, BUILD, CONFIG, config, digest, identity, panels, read, sha, timing_lock, write


def require_ready():
    path=BUILD/'readiness.json'
    if not path.exists(): raise RuntimeError('Run bash ddpg_training/run.sh preflight first')
    ready=read(path)
    if not ready.get('ready_for_user_training') or ready['identity']!=identity():
        raise RuntimeError('Preflight is incomplete or code/config/binary changed; rerun preflight')
    calibration=read(ready['calibration_file'])
    from .preflight import hardware
    if calibration['hardware']!=hardware():
        raise RuntimeError('Calibration hardware/dependency identity changed; rerun preflight')
    if any(not np.isfinite(calibration[k+'_lookup_seconds']) or calibration[k+'_lookup_seconds']<=0 for k in ('B','K')):
        raise RuntimeError('Native lookup calibration is missing')
    if sha(ready['calibration_file'])!=ready['calibration_sha256']:
        raise RuntimeError('Calibration artifact changed')
    return ready,calibration


def agents_from(cfg, seeds):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return {k:Agent(k,cfg,seeds['streams']) for k in ('B','K')}


def save_checkpoint(path, episode, agents, cfg, seeds, phase='episode_complete'):
    path=Path(path)
    if path.exists(): return
    data={'version':cfg['version'],'config_sha256':digest(cfg),'episode':episode,'phase':phase,'seeds':seeds,
          'agents':{k:a.checkpoint() for k,a in agents.items()},'torch_rng':torch.get_rng_state(),
          'numpy_rng':np.random.get_state(),'python_rng':random.getstate()}
    temporary=path.with_suffix('.tmp'); temporary.parent.mkdir(parents=True,exist_ok=True)
    torch.save(data,temporary); os.replace(temporary,path)


def load_checkpoint(path, agents, cfg, seeds):
    data=torch.load(path,map_location='cpu',weights_only=False)
    if data['config_sha256']!=digest(cfg) or data['seeds']!=seeds or data['phase']!='episode_complete':
        raise RuntimeError('Checkpoint identity or phase mismatch')
    for k,a in agents.items(): a.restore(data['agents'][k])
    torch.set_rng_state(data['torch_rng']); np.random.set_state(data['numpy_rng']); random.setstate(data['python_rng'])
    return data['episode']


def process_episode(agents, result, episode, cfg):
    rows=objective.transitions(result,cfg)
    if cfg['learning'].get('K_first_solution_only',False):
        # The first-solution task becomes absorbing after its first success.
        # Keep the real event time and finite-horizon solved-time reward, but
        # collect no subsequent K actions and no path-quality reward for K.
        # B retains its original full-trajectory objective and transitions.
        first=next((r for r in result['solutions'] if r['time']<=cfg['scene']['maxTime']),None)
        focused=copy.deepcopy(result)
        if first is not None:
            focused['trace']=[r for r in focused['trace'] if r['seq']<first['seq']]
            focused['solutions']=[first]
            for kind in ('B','K'):
                focused[kind+'_calls']=sum(r['kind']==kind for r in focused['trace'])
        kcfg=copy.deepcopy(cfg)
        kcfg['reward'].update(quality_time_weight=0.,terminal_quality_weight=0.)
        rows['K']=objective.transitions(focused,kcfg)['K']
    if cfg['learning'].get('critic_monte_carlo_weight',0)>0:
        rows={k:objective.with_monte_carlo_returns(v) for k,v in rows.items()}
    rows={k:objective.n_step(v,cfg['learning'].get(k+'_n_step',1)) for k,v in rows.items()}
    diagnostics={'episode':episode,'J':objective.score(result['solutions'],cfg),'controllers':{},
                 'seed':result['seed'],'active_seconds':result['time'],'wall_seconds':result['wall_seconds'],
                 'observation_seconds':result['observation_seconds'],'modeled_lookup_seconds':result['modeled_lookup_seconds'],
                 'python_policy_seconds':result.get('python_policy_seconds'),
                 'communication_serialization_seconds':result.get('communication_serialization_seconds'),
                 'search_sampling_collision_and_native_bookkeeping_seconds':max(0.,result['time']-
                     result.get('setup_seconds',0.)-result['observation_seconds']-result['modeled_lookup_seconds'])}
    for kind in ('B','K'):
        learning_start=time.perf_counter(); gradient_seconds=0.
        agent=agents[kind]; agent.add(rows[kind]); updates=[]; monitoring=[]
        quota=agent.quota(episode,len(rows[kind]))
        if quota and agent.updates==0:
            print('%s starts learning at episode %d: replay=%d, successful intervals=%d.'%
                  (kind,episode,agent.replay.size,agent.replay.successful),flush=True)
        for _ in range(quota):
            update_start=time.perf_counter()
            updates.append(agent.update(episode))
            gradient_seconds+=time.perf_counter()-update_start
            if agent.updates % cfg['monitoring']['uniform_replay_every_branch_updates']==0:
                monitoring.append(agent.monitor())
        first=next((r['time'] for r in result['solutions'] if r['time']<=cfg['scene']['maxTime']),None)
        before=sum(r['time']<first for r in rows[kind]) if first is not None else len(rows[kind])
        nonzero=[r for r in rows[kind] if r['reward']!=0]
        diagnostics['controllers'][kind]={'new_transitions':len(rows[kind]),'replay_size':agent.replay.size,
            'new_successful_action_intervals':sum(r['successful_followup'] for r in rows[kind]),
            'successful_action_intervals_seen':agent.replay.successful,'new_nonzero_rewards':len(nonzero),
            'actions_before_first_solution':before,'updates':updates,'monitoring':monitoring,
            'total_updates':agent.updates,'carry':agent.carry,
            'gradient_update_wall_seconds':gradient_seconds,'learning_wall_seconds':time.perf_counter()-learning_start,
            'nonzero_reward_action_positions':[i for i,r in enumerate(rows[kind]) if r['reward']!=0],
            'transition_elapsed_seconds':[r['dt'] for r in rows[kind]]}
    return diagnostics


def same_learning_result(left,right):
    # Measured optimization durations change on replay; numerical/RNG results must not.
    values=[]
    for item in (left,right):
        item=copy.deepcopy(item)
        for branch in item['controllers'].values():
            branch.pop('gradient_update_wall_seconds',None); branch.pop('learning_wall_seconds',None)
        values.append(item)
    return values[0]==values[1]


def _cached_evaluate(cfg,frozen,seeds,table,directory,**kwargs):
    result=Path(directory)/'results.json'
    if result.exists(): return read(result)
    return evaluation.evaluate(cfg,frozen,seeds,table,directory,**kwargs)


def develop(run, episode, agents, cfg, seeds, frozen, baselines):
    prefix='ep%06d'%episode
    table=run/'exports'/(prefix+'.bin')
    validation=run/'exports'/(prefix+'.validation.json')
    if not table.exists():
        print('Exporting native B/K policy tables for episode %d.'%episode,flush=True)
        tables.export(table,agents,cfg,episode)
    if not validation.exists():
        write(validation,tables.validate(table,agents,cfg))
    training_validation=run/'exports'/(prefix+'.training_observations.validation.json')
    if not training_validation.exists():
        observations=[]
        for path in reversed(sorted((run/'episodes').glob('ep*.json'))):
            observations.extend(d['observation'] for d in read(path)['result']['trace'])
            if len(observations)>=20000: break
        write(training_validation,tables.validate(table,agents,cfg,observations[:20000]))
    metrics=_cached_evaluate(cfg,frozen,seeds['development'],table,run/'development'/prefix,agents=agents)
    if episode:
        candidate={'episode':episode,'table':str(table),'checkpoint':str(run/'checkpoints'/(prefix+'.pt')),
                   'metrics':metrics['FLIT']}
        path=run/'candidates'/(prefix+'.json')
        if not path.exists(): write(path,candidate)
        print('Development ep%d: %d/%d solved; mean J %.6f'%(episode,metrics['FLIT']['successes'],len(seeds['development']),metrics['FLIT']['mean_J']),flush=True)
        # Development saturation is a warning, never a sole stopping rule.
        satfile=run/'development'/(prefix+'.saturation.json')
        if not satfile.exists():
            obs=[]
            for path in (run/'development'/prefix).rglob('ddpg_records.jsonl'):
                for line in path.read_text().splitlines():
                    for _,o,_ in json.loads(line).get('observations',[]): obs.append(o)
            saturation={}
            with torch.no_grad():
                for k,a in agents.items():
                    if obs:
                        values=a.actor(torch.from_numpy(a.state(obs))).numpy()
                        normalized=(values-a.lo)/(a.hi-a.lo)
                        saturation[k]=float(np.mean((normalized<=.01)|(normalized>=.99)))
            write(satfile,saturation)
            previous=sorted((run/'development').glob('ep*.saturation.json'))
            if len(previous)>=2:
                old=read(previous[-2])
                for k,v in saturation.items():
                    if v>.95 and old.get(k,0)>.95:
                        print('Warning: %s Actor >95%% saturated in two development evaluations; inspect curves and Q diagnostics.'%k,flush=True)
    return metrics


def train(run_path=None, resume=None):
    if resume and (Path(resume)/'complete.json').exists():
        print('Completed run is sealed; derive a new optimization run:',resume,flush=True)
        return Path(resume).resolve()
    ready,calibration=require_ready()
    with timing_lock():
        if resume:
            run=Path(resume).resolve()
            manifest=read(run/'manifest.json')
            if manifest['identity']!=identity(): raise RuntimeError('Run source/binary identity changed')
            calibration=manifest['calibration']
            cfg=read(run/'config.json'); seeds=read(run/'seeds.json'); frozen=read(run/'benchmark_snapshot.json')
        else:
            run=Path(run_path).resolve() if run_path else BASE/'runs'/('run_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+secrets.token_hex(2))
            run.mkdir(parents=True,exist_ok=False)
            cfg=copy.deepcopy(config())
            cfg['timing']['calibration'].update({k:calibration[k] for k in ('B_lookup_seconds','K_lookup_seconds')})
            seeds=panels(cfg); frozen=evaluation.freeze_benchmark(cfg)
            write(run/'config.json',cfg); write(run/'seeds.json',seeds); write(run/'benchmark_snapshot.json',frozen)
            write(run/'manifest.json',{'identity':identity(),'source_config_sha256':sha(CONFIG),'runtime_config_sha256':digest(cfg),
                'calibration':calibration,'readiness_sha256':sha(BUILD/'readiness.json'),
                'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),
                'threads':1,'preflight_episodes_in_formal_replay':False})
            write(run/'native_context.json',frozen['source'])
        print('Run:',run,flush=True)
        agents=agents_from(cfg,seeds)
        checkpoints=sorted((run/'checkpoints').glob('ep*.pt')) if (run/'checkpoints').exists() else []
        start=load_checkpoint(checkpoints[-1],agents,cfg,seeds) if checkpoints else 0
        if not checkpoints: save_checkpoint(run/'checkpoints/ep000000.pt',0,agents,cfg,seeds)
        try:
            # ep0 and fixed baselines are fresh artifacts from this run, never preflight weights.
            ep0=run/'exports/ep000000.bin'
            if not ep0.exists():
                if start: raise RuntimeError('Missing ep0 export in resumed run')
                print('Exporting fresh ep0 tables; initial native baseline evaluation follows.',flush=True)
                tables.export(ep0,agents,cfg,0)
            val=run/'exports/ep000000.validation.json'
            if not val.exists(): write(val,tables.validate(ep0,agents,cfg))
            ep0dev=_cached_evaluate(cfg,frozen,seeds['development'],ep0,run/'baselines/ep0_FIT_EIT',
                                   agents=agents if start==0 else None,algorithms=('FLIT','FIT','EIT'))
            fixed=run/'exports/fixed_B110_psiK9.bin'
            if not fixed.exists(): tables.constant(fixed,cfg)
            fixeddev=_cached_evaluate(cfg,frozen,seeds['development'],fixed,run/'baselines/fixed',fixed=True)
            baselines={'ep0':ep0dev['FLIT'],'fixed':fixeddev['FLIT'],'FIT':ep0dev['FIT'],'EIT':ep0dev['EIT']}
            # A checkpoint is saved before evaluation. Resume completes its pending evaluation first.
            if start and start % cfg['experiment']['checkpoint_and_eval_every']==0:
                develop(run,start,agents,cfg,seeds,frozen,baselines)
            max_episode=cfg['experiment']['training_episodes_max']
            for ep in range(start+1,max_episode+1):
                collected=run/'episodes'/('ep%06d.json'%ep)
                if collected.exists():
                    saved=read(collected); result=saved['result']
                    for k,a in agents.items():
                        a.explore.bit_generator.state=saved['exploration_after'][k]['rng']
                        a.z=saved['exploration_after'][k]['z']
                else:
                    result=runtime.episode(cfg,seeds['training'][ep-1],agents,ep,calibration,
                        run/'stderr'/('ep%06d.log'%ep),run/'native_context.json')
                    write(collected,{'result':result,'exploration_after':{
                        k:{'rng':a.explore.bit_generator.state,'z':a.z} for k,a in agents.items()}})
                diagnostics=process_episode(agents,result,ep,cfg)
                log=run/'learning'/('ep%06d.json'%ep)
                if log.exists():
                    if not same_learning_result(read(log),diagnostics): raise RuntimeError('Recovered gradient/replay sequence differs from committed episode '+str(ep))
                else: write(log,diagnostics)
                if ep%16==0 or ep==1:
                    print('Episode %d/%d J=%.5f B/K replay=%d/%d updates=%d/%d'%(ep,max_episode,diagnostics['J'],
                        agents['B'].replay.size,agents['K'].replay.size,agents['B'].updates,agents['K'].updates),flush=True)
                if ep==128 or ep%cfg['experiment']['checkpoint_and_eval_every']==0 or ep==max_episode:
                    save_checkpoint(run/'checkpoints'/('ep%06d.pt'%ep),ep,agents,cfg,seeds)
                if ep%cfg['experiment']['checkpoint_and_eval_every']==0 or ep==max_episode:
                    develop(run,ep,agents,cfg,seeds,frozen,baselines)
            candidates=[read(p) for p in sorted((run/'candidates').glob('ep*.json'))]
            selected=evaluation.select(candidates,baselines,cfg)
            if not (run/'selected.json').exists(): write(run/'selected.json',selected)
            # Lock the selected model before touching the independent panel.
            selected=read(run/'selected.json')
            selected_agents=agents_from(cfg,seeds)
            load_checkpoint(selected['checkpoint'],selected_agents,cfg,seeds)
            test=_cached_evaluate(cfg,frozen,seeds['test'],selected['table'],run/'independent_test/selected_FIT_EIT',
                                  agents=selected_agents,algorithms=('FLIT','FIT','EIT'))
            ep0test=_cached_evaluate(cfg,frozen,seeds['test'],ep0,run/'independent_test/ep0')
            fixedtest=_cached_evaluate(cfg,frozen,seeds['test'],fixed,run/'independent_test/fixed',fixed=True)
            summary={'selected':selected,'test_speed_vs_FIT':evaluation.speed(test['FLIT'],test['FIT'],cfg),
                     'test_speed_vs_EIT':evaluation.speed(test['FLIT'],test['EIT'],cfg),
                     'test_successes':{k:v['successes'] for k,v in test.items() if k in ('FLIT','FIT','EIT')},
                     'ep0_test_successes':ep0test['FLIT']['successes'],'fixed_test_successes':fixedtest['FLIT']['successes'],
                     'completed_training_episodes':max_episode,'visual_goal':'requires_complete_report_and_user_judgment'}
            if not (run/'complete.json').exists(): write(run/'complete.json',summary)
            print('Training and independent evaluation complete:',run/'complete.json',flush=True)
        except BaseException as error:
            folder=run/'interruptions'; folder.mkdir(exist_ok=True)
            write(folder/('event_%03d.json'%len(list(folder.glob('event_*.json')))),
                  {'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc(),
                   'latest_full_checkpoint':str(sorted((run/'checkpoints').glob('ep*.pt'))[-1]),
                   'recovery':'Resume reuses fully saved episode trajectories and replays their gradients since the checkpoint. Interrupted unsaved episodes retain stderr and retry the same seed.'})
            try:
                save_checkpoint(run/'interruptions'/('diagnostic_state_%03d.pt'%len(list(folder.glob('event_*.json')))),
                                locals().get('ep',start),agents,cfg,seeds,phase='diagnostic_not_resumable')
            except BaseException as saving_error:
                print('Could not save diagnostic state:',saving_error,flush=True)
            raise
    return run
