"""Bounded PC4 Actor continuation with training-only context and real returns."""
import copy
import subprocess
import time
from pathlib import Path
import numpy as np
import torch

from . import pc4, evaluation, native_evaluation, objective, runtime, tables
from .common import BASE, BUILD, ROOT, config, digest, environment, identity, panels, read, run_json, sha, timing_lock, write
from .optimization import inherit
from .preflight import hardware
from .training import agents_from, process_episode, save_checkpoint

REVIEW=BASE/'review/pc4_refine_20261114'


def initial_agents(cfg,seeds):
    agents=agents_from(cfg,seeds)
    origin=inherit(agents,cfg,ROOT/cfg['continuation']['parent_checkpoint'])
    if any(a.replay.size or a.updates for a in agents.values()):
        raise RuntimeError('Inherited Actor unexpectedly carried learning state')
    return agents,origin


def review(run,ep,agents,cfg,frozen,protocol):
    name='ep%06d'%ep;table=run/'exports'/(name+'.bin')
    print('Export PC4 refinement',ep,flush=True)
    tables.export(table,agents,cfg,ep)
    observations=[];Krows=[]
    for p in reversed(sorted((run/'episodes').glob('ep*.json'))):
        rows=read(p)['result']['trace'];observations.extend(d['observation'] for d in rows)
        Krows.extend(d for d in rows if d['kind']=='K')
        if len(observations)>=20000:break
    validation={'uniform':tables.validate(table,agents,cfg),
                'recent_actual':tables.validate(table,agents,cfg,observations[:20000])}
    if Krows:
        rows=Krows[:20000];obs=np.asarray([d['observation'] for d in rows]);stats=np.asarray([d['statistics'] for d in rows])
        lookup=np.asarray(run_json([BUILD/'paper_training_worker','--lookup',table],obs.tolist()))[:,1]
        with torch.no_grad():direct=agents['K'].actor(torch.from_numpy(agents['K'].state(obs))).numpy().reshape(-1)
        scale=cfg['planner']['rgg_eta']*np.e*(1+1/4)*np.log(np.maximum(2,stats[:,0]))
        validation['K_request_different_rate_actual_q']=float(np.mean(
            np.minimum(np.ceil(scale*lookup),stats[:,4])!=np.minimum(np.ceil(scale*direct),stats[:,4])))
    write(run/'exports'/(name+'.validation.json'),validation)
    metrics=pc4.native_panel(cfg,frozen,table,run/'development'/name,
        protocol['development_root'],cfg['experiment']['development_seeds'])
    health={}
    for kind,a in agents.items():
        health[kind]=pc4.diagnostic_health(a)
        obs=np.random.default_rng(515).uniform(size=(2000,3))
        with torch.no_grad():actions=a.actor(torch.from_numpy(a.state(obs))).numpy().reshape(-1)
        health[kind]['uniform_action_quantiles']=np.quantile(actions,[0,.1,.5,.9,1]).tolist()
    candidate={'episode':ep,'table':str(table),'checkpoint':str(run/'checkpoints'/(name+'.pt')),
               'metrics':metrics,'curves':pc4.curves(metrics,cfg),'health':health}
    write(run/'candidates'/(name+'.json'),candidate)
    print('REFINEMENT CHECKPOINT',ep,candidate['curves'],'health',health,flush=True)


def main():
    cfg=config(BASE/'configs/pc4_fuzzy_ddpg_v2.json')
    # Finish the old diagnostic before touching its shared timing resource.
    for _ in range(600):
        if (BASE/'runs/pc4_ddpg_v1/deployment_diagnostics/variant_checks/selection.json').exists():break
        time.sleep(1)
    else:raise RuntimeError('First-stage deployment review did not finish')
    time.sleep(2)
    with (REVIEW/'unit_tests.log').open('x') as log:
        subprocess.run(['python3','-m','unittest','discover','-s','ddpg_training/tests','-v'],
            cwd=ROOT,env=environment(),stdout=log,stderr=subprocess.STDOUT,check=True)
    registered=read(REVIEW/'registration.json');seeds=panels(cfg)
    roots=registered['roots']
    protocol={'seeds':seeds,'diagnostic_root':roots[0],'development_root':roots[1],
              'test_root':roots[2],'secondary_development_root':roots[3],
              'training_parent_episode':192,'new_training_episodes':128,
              'review_episodes':[256,320],'independent_test_not_used_during_selection':True}
    write(REVIEW/'protocol.json',protocol)
    frozen=evaluation.freeze_benchmark(cfg)
    run=BASE/'runs/pc4_ddpg_v2';run.mkdir(exist_ok=False)
    with timing_lock():
        verified=identity()
        # Native code/binaries are unchanged from the successful PC4 v1 preflight.
        old=read(BASE/'runs/pc4_ddpg_v1/manifest.json')['identity']
        for p in ('ddpg_training/cpp/worker.cpp','ddpg_training/build/paper_training_worker',
                  'ompl/pdt/build-fuzzy/bin/benchmark','ompl/pdt/src/factories/src/learned_flit.cpp'):
            if verified[p]!=old[p]:raise RuntimeError('Refinement native runtime changed: '+p)
        agents,origin=initial_agents(cfg,seeds)
        initial=pc4.linked_table(origin['parent_model'],run/'exports/initial_parent192.bin',cfg,
            'inherited_PC4_v1_Actor_before_refinement_no_additional_learning',
            {'episode':192,'source_checkpoint':origin['checkpoint'],'source_config_sha256':read(origin['parent_model']+'.json')['config_sha256'],
             'original_training_scene':read(origin['parent_model']+'.json')['scene'],'original_training_planner':read(origin['parent_model']+'.json')['planner']})
        validation=tables.validate(initial,agents,cfg)
        calibration=run_json([BUILD/'paper_training_worker','--calibrate',initial])
        calibration.update(hardware=hardware(),worker_sha256=sha(BUILD/'paper_training_worker'),
                           native_binary_sha256=sha(native_evaluation.NATIVE))
        write(run/'config.json',cfg);write(run/'seeds.json',seeds);write(run/'protocol.json',protocol)
        write(run/'origin.json',origin);write(run/'calibration.json',calibration)
        write(run/'benchmark_snapshot.json',frozen);write(run/'native_context.json',frozen['source'])
        smoke_dir=REVIEW/'preflight';smoke_dir.mkdir()
        smoke_seeds=panels(cfg,819450127334)
        smoke_agents,_=initial_agents(cfg,smoke_seeds)
        smoke=[]
        for i in range(4):
            result=runtime.episode(cfg,smoke_seeds['training'][i],smoke_agents,193,calibration,
                smoke_dir/('smoke%d.stderr'%i),run/'native_context.json')
            write(smoke_dir/('smoke%d.json'%i),result)
            smoke.append(pc4.check_episode(result,cfg))
            rows=objective.transitions(result,cfg)
            if not all(all(len(row['critic_context'])==2 for row in group) for group in rows.values()):
                raise RuntimeError('Missing real training Critic context')
        if any(a.replay.size or a.updates for a in smoke_agents.values()):raise RuntimeError('Smoke contaminated replay')
        if not all(any(s['successful_intervals'][k] for s in smoke) for k in ('B','K')):
            raise RuntimeError('Missing successful real branch interval')
        pc4.assert_checkpoint_equal(agents['K'].actor.state_dict(),agents['K'].target_actor.state_dict())
        write(smoke_dir/'result.json',{'passed':True,'smoke':smoke,'lookup_validation':validation,
            'smoke_in_formal_replay':0,'native_runtime_unchanged':True,'preserved':pc4.check_preserved()})
        source=run/'source_snapshot'
        for p in verified:
            if p.endswith(('.py','.cpp','.h','.inc','.sh','.json','.txt')):
                import shutil
                target=source/p;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,target)
        write(run/'manifest.json',{'identity':verified,'config_sha256':digest(cfg),
            'parent':origin,'native_binary_sha256':sha(native_evaluation.NATIVE),
            'fresh_critics_replay_optimizers_rng':True,'smoke_in_formal_replay':0})
        save_checkpoint(run/'checkpoints/ep000192.pt',192,agents,cfg,seeds)
        baseline=pc4.native_panel(cfg,frozen,initial,run/'baselines/parent192',protocol['development_root'],64)
        write(run/'baselines/parent192.summary.json',pc4.curves(baseline,cfg))
        for ep in range(193,321):
            result=runtime.episode(cfg,seeds['training'][ep-1],agents,ep,calibration,
                run/'stderr'/('ep%06d.log'%ep),run/'native_context.json')
            write(run/'episodes'/('ep%06d.json'%ep),{'result':result,'exploration_after':{
                k:{'rng':a.explore.bit_generator.state,'z':a.z} for k,a in agents.items()}})
            diagnostics=process_episode(agents,result,ep,cfg)
            write(run/'learning'/('ep%06d.json'%ep),diagnostics)
            if ep%8==0:print('PC4 refinement ep%d/320 J=%.5f updates=%d/%d'%(ep,diagnostics['J'],agents['B'].updates,agents['K'].updates),flush=True)
            if ep in (256,320):
                save_checkpoint(run/'checkpoints'/('ep%06d.pt'%ep),ep,agents,cfg,seeds)
                review(run,ep,agents,cfg,frozen,protocol)
        if identity()!=verified:raise RuntimeError('Source changed during bounded refinement')
        write(run/'review.json',{'last_episode':320,'new_training_episodes':128,'formal_updates':{k:a.updates for k,a in agents.items()},
            'not_finalized':True,'status':'bounded_refinement_complete_independent_test_untouched'})
        print('PC4 bounded refinement complete',flush=True)


if __name__=='__main__':main()
