"""Fresh PC4 workflow using shared DDPG learning and the native PDT evaluator.

No daily configuration is modified. All RNG roots precede measurements, and
each native panel is a complete experiment; interrupted panels are retained.
"""
import copy
import datetime
import os
import math
from pathlib import Path
import secrets
import shutil
import subprocess
import traceback

import numpy as np
import torch

from . import evaluation, native_evaluation, objective, runtime, tables
from .common import BASE, BUILD, ROOT, config, digest, environment, identity, panels, read, run_json, sha, timing_lock, write
from .preflight import hardware
from .training import agents_from, load_checkpoint, process_episode, save_checkpoint, same_learning_result

REVIEW = BASE/'review/pc4_20261114'


def readiness_path(cfg):
    return BUILD/('readiness_'+cfg['version']+'.json')


def register(cfg):
    REVIEW.mkdir(parents=True, exist_ok=True)
    path=REVIEW/'protocol.json'
    if not path.exists():
        seeds=panels(cfg)
        roots=read(REVIEW/'registration.json')['roots']
        write(path,{'seeds':seeds,'diagnostic_root':roots[0],'development_root':roots[1],
            'test_root':roots[2],'secondary_development_root':roots[3],
            'streams_registered_before_any_policy_diagnostic':True,
            'geometry_registration':str(REVIEW/'registration.json'),
            'date':'2026-11-14 America/Los_Angeles','max_episodes':1024,
            'annealing_end_episode':1024,'review_episodes':[256,512],
            'final_benchmark':'user runs final complete 100-run report',
            'daily_configuration_sha256':{str(p.relative_to(ROOT)):sha(p) for p in (
                ROOT/'ompl/pdt/parameters/demo/benchmark_demo.json',
                ROOT/'ompl/pdt/parameters/defaults/planners/default_FLITSTAR.json',
                ROOT/'ompl/pdt/parameters/defaults/contexts/default_profile_a.json',
                ROOT/'ompl/pdt/parameters/defaults/contexts/default_profile_c.json')}})
    return read(path)


def diagnostic_health(agent):
    """Observe checkpoint health without advancing any resumable RNG/counter."""
    rng=copy.deepcopy(agent.monitor_rng.bit_generator.state)
    counters=agent.bad_checks,agent.flat_action_checks
    try: return agent.monitor()
    finally:
        agent.monitor_rng.bit_generator.state=rng
        agent.bad_checks,agent.flat_action_checks=counters


def check_preserved():
    checks={}
    for scene in ('pa4','pa8','pa16'):
        result=subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=ROOT/'repeat_assets'/scene,
            capture_output=True,text=True,check=True)
        checks[scene+'_archive_files']=len(result.stdout.splitlines())
    for path, expected in read(REVIEW/'protocol.json')['daily_configuration_sha256'].items():
        if sha(ROOT/path)!=expected: raise RuntimeError('Daily configuration changed: '+path)
    return dict(checks,daily_configurations_unchanged=True)


def require_ready(config_path):
    cfg=config(config_path)
    ready=read(readiness_path(cfg))
    if not ready['passed'] or ready['identity']!=identity() or ready['config_sha256']!=digest(cfg):
        raise RuntimeError('PC4 preflight identity changed; rerun preflight with this config')
    calibration=read(ready['calibration_file'])
    if (calibration['hardware']!=hardware() or calibration['worker_sha256']!=sha(BUILD/'paper_training_worker')
            or ready['calibration_sha256']!=sha(ready['calibration_file'])):
        raise RuntimeError('PC4 calibration identity changed')
    if any(not np.isfinite(calibration[k+'_lookup_seconds']) or calibration[k+'_lookup_seconds']<=0 for k in ('B','K')):
        raise RuntimeError('Invalid lookup calibration')
    return ready,calibration


def linked_table(source, destination, cfg, role, extra=None):
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if not destination.exists():
        try: os.link(source,destination)
        except OSError as error:
            if error.errno!=18: raise
            shutil.copyfile(source,destination)
    if not Path(str(destination)+'.json').exists():
        tables.metadata(destination,cfg,role,extra)
    tables.validate_identity(destination,cfg)
    return destination


def native_panel(cfg,frozen,table,directory,root,runs,algorithms=('EIT','FIT','FLIT')):
    """Never splice interrupted experiments; preserve each failed attempt."""
    directory=Path(directory)
    attempt=directory
    index=0
    while (attempt/'request.json').exists() and not (attempt/'results.json').exists():
        index+=1
        attempt=directory.with_name(directory.name+'_attempt%02d'%index)
    tables.validate_identity(table,cfg)
    return native_evaluation.evaluate(cfg,frozen,table,attempt,root,runs,algorithms=algorithms)


def same_policy_specification(left,right):
    """Export threading affects file generation only, not the trained policy."""
    values=[]
    for cfg in (left,right):
        cfg=copy.deepcopy(cfg);cfg['deployment'].pop('export_cpu_threads',None)
        values.append(cfg)
    return values[0]==values[1]


def diagnostic_source(cfg,label):
    p=cfg['planner']
    return REVIEW/'diagnostics'/('%s_B%d_C%d'%(label,p['initialBatchSize'],p['numInitialCollisionChecks']))


def reuse_diagnostic(cfg,label,table,directory,protocol):
    source=diagnostic_source(cfg,label)
    if config(source/'config.json')!=cfg: raise RuntimeError('Baseline specification changed')
    result=read(source/'development/results.json'); provenance=result['identity']
    if (provenance['binary_sha256']!=sha(native_evaluation.NATIVE) or
            provenance['root_seed']!=protocol['development_root'] or
            provenance['runs_per_planner']!=cfg['experiment']['development_seeds'] or
            provenance['table_sha256']!=sha(table)):
        raise RuntimeError('Baseline identity changed')
    parsed=native_evaluation.parse_csv(result['raw_csv'],cfg,provenance['runs_per_planner'],provenance['algorithms'])
    if digest(parsed)!=digest({k:result[k] for k in parsed}): raise RuntimeError('Baseline CSV changed')
    write_once(Path(directory)/'results.json',result)
    write_once(Path(directory)/'reuse.json',{'source':str(source/'development'),
        'source_results_sha256':sha(source/'development/results.json'),'raw_csv_sha256':sha(result['raw_csv']),
        'additional_native_planning_runs':0,'counts_as_one_original_experiment':True})
    return result


def curves(metrics,cfg):
    H=cfg['scene']['maxTime']
    result={}
    for key in ('FLIT','FIT','EIT'):
        if key not in metrics: continue
        group=metrics[key]
        values=[]
        for t in (H*.05,H*.1,H*.25,H*.5,H):
            costs=[next((c for et,c in reversed(r['events']) if et<=t),float('inf')) for r in group['runs']]
            values.append({'time':t,'successes':int(sum(np.isfinite(costs))),
                'median_cost':native_evaluation.finite(evaluation.pdt_median(costs))})
        result[key]={'successes':group['successes'],'mean_J':group['mean_J'],
            'initial_cost_median':group['initial_cost_median'],'final_cost_median':group['final_cost_median'],
            'cost_curve_samples':values}
    result['comparison']=metrics.get('comparison',{})
    return result


def rank(metrics):
    gains=[r['mean_time_reduction'] for r in metrics['comparison'].values()]
    # Finite sentinel only for ordering incomplete panels, never a reported gain.
    # Completeness sorts first; null quantiles and their reasons remain intact.
    return (metrics['FLIT']['successes'],all(g is not None for g in gains),
        min(gains) if all(g is not None for g in gains) else -1e300,
        metrics['FLIT']['mean_J'],-(metrics['FLIT']['final_cost_median'] or 1e300))


def preflight(config_path):
    cfg=config(config_path); register(cfg)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    evidence=REVIEW/('preflight_'+stamp); evidence.mkdir()
    write(evidence/'config.json',cfg)
    print('PC4 preflight:',evidence,flush=True)
    try:
        with (evidence/'build.log').open('x') as log:
            subprocess.run(['cmake','-S',str(BASE),'-B',str(BUILD),'-DCMAKE_BUILD_TYPE=Release'],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run(['cmake','--build',str(BUILD),'-j2'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        with (evidence/'tests.log').open('x') as log:
            subprocess.run(['python3','-m','unittest','discover','-s','ddpg_training/tests','-v'],
                cwd=ROOT,env=environment(),stdout=log,stderr=subprocess.STDOUT,check=True)
        verified=identity()
        # Use the real native loader to verify that evaluation horizons can
        # differ from the immutable 0.3-second training budget for PC4 too.
        budget_checks=[]
        for horizon in (.1,.3,.6):
            frozen_budget=evaluation.freeze_benchmark(cfg)
            request=copy.deepcopy(frozen_budget['source'])
            request['planner']=copy.deepcopy(frozen_budget['planners'])
            request['planner']['default_FLITSTAR']['tensorFile']=str(diagnostic_source(cfg,'ep0')/'policy.bin')
            request['experiment'].update(executable='any',planners=['default_FLITSTAR'])
            for kind in ('Context','Planner','Objective','Report'):
                request['experiment']['loadDefault'+kind+'Config']=False
            request['context'][cfg['scene']['name']]['maxTime']=horizon
            request_path=evidence/('budget_'+str(horizon)+'.json');write(request_path,request)
            process=subprocess.run([str(ROOT/'ompl/pdt/build-fuzzy/bin/learned_flit_budget_check'),'-c',str(request_path)],
                cwd=ROOT,env=environment(),capture_output=True,text=True,timeout=30)
            (evidence/('budget_'+str(horizon)+'.log')).write_text(process.stdout+process.stderr)
            if process.returncode or 'BUDGET_VALIDATED' not in process.stdout:
                raise RuntimeError('PC4 evaluation budget override rejected')
            budget_checks.append({'evaluation_budget':horizon,'training_budget':cfg['scene']['maxTime'],'passed':True})
        write(evidence/'budget_checks.json',budget_checks)
        fixture=evidence/'affine.bin'
        axis=np.arange(tables.N,dtype=np.float64)/(tables.N-1)
        with fixture.open('xb') as f:
            tables._header(f)
            (20+180*(.2*axis[:,None,None]+.3*axis[None,:,None]+.5*axis[None,None,:])).astype('<f4').tofile(f)
            (3+12*(.7*axis[:,None,None]+.2*axis[None,:,None]+.1*axis[None,None,:])).astype('<f4').tofile(f)
        tables.metadata(fixture,cfg,'affine_calibration_fixture_not_model')
        probes=np.vstack((np.random.default_rng(115).uniform(size=(20000,3)),[[0,0,0],[1,1,1]]))
        lookup=np.asarray(run_json([BUILD/'paper_training_worker','--lookup',fixture],probes.tolist()))
        expected=np.column_stack((20+180*(probes@np.array([.2,.3,.5])),3+12*(probes@np.array([.7,.2,.1]))))
        error=np.max(np.abs(lookup-expected),axis=0)
        if np.any(error>[2e-5,2e-6]): raise RuntimeError('Affine lookup mismatch')
        with timing_lock():
            calibration=run_json([BUILD/'paper_training_worker','--calibrate',fixture])
            calibration.update(hardware=hardware(),worker_sha256=sha(BUILD/'paper_training_worker'),
                native_binary_sha256=sha(native_evaluation.NATIVE),fixture_sha256=sha(fixture))
            write(evidence/'calibration.json',calibration)
            # Isolated streams: these eight smoke runs never enter the formal replay.
            seeds=panels(cfg,732419052171)
            # Isolated agents share only initial tensors with diagnostics; their
            # smoke episodes and mutated states never enter the formal run.
            seeds['streams']=register(cfg)['seeds']['streams']
            write(evidence/'seeds.json',seeds)
            frozen=evaluation.freeze_benchmark(cfg); write(evidence/'benchmark_snapshot.json',frozen)
            write(evidence/'native_context.json',frozen['source'])
            agents=agents_from(cfg,seeds)
            save_checkpoint(evidence/'ep0.pt',0,agents,cfg,seeds)
            restored=agents_from(cfg,seeds); load_checkpoint(evidence/'ep0.pt',restored,cfg,seeds)
            for k in agents:
                assert_checkpoint_equal(agents[k].checkpoint(),restored[k].checkpoint())
            del restored
            table=linked_table(diagnostic_source(cfg,'ep0')/'policy.bin',evidence/'ep0.bin',cfg,
                'preflight_untrained_reuse',{'episode':0,'isolated_smoke_replay':True})
            uniform=tables.validate(table,agents,cfg)
            smoke=[]; observations=[]; successes={'B':0,'K':0}
            for i in range(4):
                result=runtime.episode(cfg,seeds['training'][i],agents,1,calibration,
                    evidence/('smoke%d.stderr'%i),evidence/'native_context.json',explore=i in (1,2))
                write(evidence/('smoke%d.json'%i),result)
                smoke.append(check_episode(result,cfg))
                for k in successes: successes[k]+=smoke[-1]['successful_intervals'][k]
                observations.extend(d['observation'] for d in result['trace'])
            request={'scene':cfg['scene'],'planner':cfg['planner'],'mode':'native',
                'seed':seeds['training'][4],'table':str(table),'trace':True,
                'native_context_config':str(evidence/'native_context.json')}
            native=run_json([BUILD/'paper_training_worker'],request)
            write(evidence/'native_worker.json',native); smoke.append(check_episode(native,cfg))
            observations.extend(d['observation'] for d in native['trace'])
            collected=tables.validate(table,agents,cfg,observations)
            # Report actual q/available-node effects of lookup approximation.
            K=[d for d in native['trace'] if d['kind']=='K']
            if K:
                obs=np.asarray([d['observation'] for d in K]); stats=np.asarray([d['statistics'] for d in K])
                values=np.asarray(run_json([BUILD/'paper_training_worker','--lookup',table],obs.tolist()))[:,1]
                with torch.no_grad(): direct=agents['K'].actor(torch.from_numpy(agents['K'].state(obs))).numpy().reshape(-1)
                scale=cfg['planner']['rgg_eta']*np.e*(1+1/cfg['scene']['dimensions'])*np.log(np.maximum(2,stats[:,0]))
                collected['K_request_different_rate_actual_q']=float(np.mean(
                    np.minimum(np.ceil(scale*values),stats[:,4])!=np.minimum(np.ceil(scale*direct),stats[:,4])))
            panel=native_panel(cfg,frozen,table,evidence/'native_smoke',seeds['development'][0],1)
            rejections={}
            for label,change in [('wrong_scene',{'scene':dict(cfg['scene'],free_volume=-1.0)}),
                                 ('wrong_context',{'scene':dict(cfg['scene'],start=[-.3]+[0]*3)})]:
                bad=copy.deepcopy(request); bad.update(change)
                proc=subprocess.run([str(BUILD/'paper_training_worker')],input=__import__('json').dumps(bad),
                    text=True,capture_output=True,env=environment(),cwd=ROOT,timeout=30)
                event=__import__('json').loads(proc.stdout)
                if proc.returncode==0 or event.get('event')!='error': raise RuntimeError('Bad scene accepted')
                rejections[label]=event
            badmeta=copy.deepcopy(read(str(table)+'.json')); badmeta['observation_version']='wrong'
            badtable=evidence/'bad_metadata.bin'; os.link(table,badtable); write(str(badtable)+'.json',badmeta)
            proc=subprocess.run([str(BUILD/'paper_training_worker'),'--lookup',str(badtable)],input='[[0,0,0]]',
                text=True,capture_output=True,env=environment(),timeout=30)
            if proc.returncode==0: raise RuntimeError('Bad metadata accepted')
            rejections['bad_metadata']=proc.stdout
            if not all(successes.values()): raise RuntimeError('Smoke has no successful real action interval for a branch')
            if any(a.updates or a.replay.size for a in agents.values()): raise RuntimeError('Smoke leaked into replay')
            result={'passed':True,'config_sha256':digest(cfg),'identity':verified,
                'evidence_directory':str(evidence),'calibration_file':str(evidence/'calibration.json'),
                'calibration_sha256':sha(evidence/'calibration.json'),'smoke_episodes':8,
                'smoke':smoke,'successful_action_intervals':successes,'uniform_validation':uniform,
                'collected_validation':collected,'affine_max_error':error.tolist(),
                'checkpoint_full_state_roundtrip':True,'rejections':rejections,
                'preserved':check_preserved(),'formal_replay_smoke_count':0}
        if identity()!=verified: raise RuntimeError('Source changed during preflight')
        write(evidence/'result.json',result); write(readiness_path(cfg),result,replace=True)
        print('PC4 preflight passed:',result,flush=True)
        return result
    except BaseException:
        write(evidence/'failure.json',{'traceback':traceback.format_exc()})
        raise


def assert_checkpoint_equal(a,b):
    if isinstance(a,dict):
        if a.keys()!=b.keys(): raise RuntimeError('Checkpoint keys differ')
        for key in a: assert_checkpoint_equal(a[key],b[key])
    elif isinstance(a,(list,tuple)):
        if len(a)!=len(b): raise RuntimeError('Checkpoint length differs')
        for x,y in zip(a,b): assert_checkpoint_equal(x,y)
    elif isinstance(a,torch.Tensor): torch.testing.assert_close(a,b,rtol=0,atol=0)
    elif isinstance(a,np.ndarray):
        if not np.array_equal(a,b,equal_nan=True): raise RuntimeError('Checkpoint array differs')
    elif a!=b: raise RuntimeError('Checkpoint scalar differs')


def check_episode(result,cfg):
    if not result['valid'] or result['K_calls']!=result['NN_calls']: raise RuntimeError('Invalid path or K cache accounting')
    rows=objective.transitions(result,cfg)
    first=next((s['time'] for s in result['solutions'] if s['time']<=cfg['scene']['maxTime']),None)
    for d in result['trace']:
        q=max(2,d['statistics'][0])
        dimension=cfg['scene']['dimensions']
        ball=math.pi**(dimension/2)/math.gamma(dimension/2+1)
        expected=cfg['planner']['rgg_eta']*(2*(1+1/dimension)*(cfg['scene']['free_volume']/ball)*np.log(q)/q)**(1/dimension)
        if abs(d['statistics'][2]-expected)>1e-12: raise RuntimeError('PC4 observation radius mismatch')
    first_query=next((d for d in result['trace'] if d['kind']=='K'),None)
    if first_query and first_query['statistics'][0]!=cfg['planner']['initialBatchSize']:
        raise RuntimeError('Initial batch/endpoints mismatch')
    if first_query and any(d['kind']=='B' and d['seq']<first_query['seq'] for d in result['trace']):
        raise RuntimeError('B issued before initial search')
    return {'B_calls':result['B_calls'],'K_calls':result['K_calls'],'cache_hits':result['neighbor_cache_hits'],
        'first_solution_seconds':first,'J':objective.score(result['solutions'],cfg),
        'B_actions_before_first':sum(d['time']<first for d in rows['B']) if first else len(rows['B']),
        'successful_intervals':{k:sum(r['successful_followup'] for r in rows[k]) for k in rows},
        'observation_seconds':result['observation_seconds'],'active_seconds':result['time']}


def diagnose(config_path):
    cfg=config(config_path); protocol=register(cfg)
    directory=REVIEW/'diagnostics';directory.mkdir(exist_ok=True)
    agents=agents_from(cfg,protocol['seeds'])
    initial=directory/'ep0.bin'
    if not initial.exists(): tables.export(initial,agents,cfg,0)
    if not (directory/'ep0.validation.json').exists():
        write(directory/'ep0.validation.json',tables.validate(initial,agents,cfg))
    records=[]
    with timing_lock():
        for batch,checks in ((100,15),(200,15),(200,7)):
            variant=copy.deepcopy(cfg);variant['planner'].update(initialBatchSize=batch,numInitialCollisionChecks=checks)
            path=diagnostic_source(variant,'ep0');path.mkdir(exist_ok=True)
            table=linked_table(initial,path/'policy.bin',variant,'untrained_parameter_diagnostic')
            write_once(path/'config.json',variant)
            metrics=native_panel(variant,evaluation.freeze_benchmark(variant),table,path/'screen',
                protocol['diagnostic_root'],16,algorithms=('FLIT',))
            score=[metrics['FLIT']['successes'],metrics['FLIT']['mean_J'],-(metrics['FLIT']['final_cost_median'] or 1e300)]
            records.append({'planner':variant['planner'],'score':score,'curves':curves(metrics,variant),'directory':str(path)})
        selected=copy.deepcopy(cfg);selected['planner']=max(records,key=lambda row:row['score'])['planner']
        for label,values in [('ep0',None),('fixed110_9',(110,9)),('boundary200_3',(200,3))]:
            path=diagnostic_source(selected,label);path.mkdir(exist_ok=True)
            table=path/'policy.bin'
            if values is None:linked_table(initial,table,selected,'untrained_ep0_actor',{'episode':0})
            elif not table.exists():tables.constant(table,selected,values)
            write_once(path/'config.json',selected)
            metrics=native_panel(selected,evaluation.freeze_benchmark(selected),table,path/'development',
                protocol['development_root'],selected['experiment']['development_seeds'],
                algorithms=('EIT','FIT','FLIT') if values is None else ('FLIT',))
            write_once(path/'development.summary.json',curves(metrics,selected))
        write_once(directory/'selection.json',{'screen':records,'planner':selected['planner'],
            'selection_basis':'complete native FLIT-only 16-run screen, success then trajectory quality; separate 64-run baseline',
            'controls_scope':'FLIT-only complete panels; not paired with the three-planner panel'})
        output=BASE/'configs/pc4_fuzzy_ddpg_v1_selected.json';write_once(output,selected)
    print('PC4 selected training configuration:',output,flush=True)
    return output


def write_once(path,value):
    if not Path(path).exists(): write(path,value)
    elif read(path)!=value: raise RuntimeError('Frozen artifact changed: '+str(path))


def train(config_path,run_path=None,resume=None,until=None,finalize=False):
    cfg=config(config_path); ready,calibration=require_ready(config_path)
    protocol=register(cfg)
    run=Path(resume or run_path or BASE/'runs/pc4_ddpg_v1').resolve()
    with timing_lock():
        if resume:
            if (run/'complete.json').exists(): raise RuntimeError('Completed PC4 run is sealed')
            if read(run/'manifest.json')['identity']!=identity(): raise RuntimeError('PC4 source identity changed')
            frozen=evaluation.freeze_benchmark(cfg)
            saved=read(run/'config.json')
            if saved!=cfg: raise RuntimeError('Resume config changed')
            seeds=read(run/'seeds.json'); calibration=read(run/'calibration.json')
            frozen=read(run/'benchmark_snapshot.json')
        else:
            if finalize: raise ValueError('Finalize requires --resume')
            if not (REVIEW/'diagnostics/selection.json').exists(): raise RuntimeError('PC4 parameter diagnostics missing')
            if cfg['planner']!=read(REVIEW/'diagnostics/selection.json')['planner']:
                raise RuntimeError('Training planner differs from frozen diagnostics')
            run.mkdir(parents=True,exist_ok=False)
            seeds=protocol['seeds']; frozen=evaluation.freeze_benchmark(cfg)
            write(run/'config.json',cfg); write(run/'seeds.json',seeds); write(run/'calibration.json',calibration)
            write(run/'benchmark_snapshot.json',frozen); write(run/'native_context.json',frozen['source'])
            write(run/'protocol.json',protocol)
            source=run/'source_snapshot'
            for p in identity():
                if p.endswith(('.py','.cpp','.h','.inc','.sh','.json','.txt')):
                    target=source/p; target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(ROOT/p,target)
            write(run/'manifest.json',{'identity':identity(),'specification_sha256':sha(config_path),
                'config_sha256':digest(cfg),'calibration_sha256':sha(run/'calibration.json'),
                'readiness_sha256':sha(readiness_path(cfg)),'preflight_smoke_in_replay':0,
                'fresh_actor_critic_replay_optimizer_rng':True,'final_benchmark':'user'})
        agents=agents_from(cfg,seeds)
        cps=sorted((run/'checkpoints').glob('ep*.pt'))
        start=load_checkpoint(cps[-1],agents,cfg,seeds) if cps else 0
        if not cps: save_checkpoint(run/'checkpoints/ep000000.pt',0,agents,cfg,seeds)
        try:
            if finalize: return finish(run,cfg,frozen,protocol)
            if start>=128:
                checkpoint_review(run,start,agents,cfg,seeds,frozen,protocol)
            maximum=until or 256
            if maximum>cfg['experiment']['training_episodes_max'] or maximum%64 or maximum<start:
                raise ValueError('Review episode must be a checkpoint within the registered 1024 cap')
            if start==0:
                checkpoint_review(run,0,agents,cfg,seeds,frozen,protocol)
                for label,values in [('fixed110_9',(110,9)),('boundary200_3',(200,3))]:
                    table=run/'exports'/(label+'.bin')
                    if not table.exists(): tables.constant(table,cfg,values)
                    metrics=reuse_diagnostic(cfg,label,table,run/'baselines'/label,protocol)
                    write_once(run/'baselines'/(label+'.summary.json'),curves(metrics,cfg))
            for ep in range(start+1,maximum+1):
                path=run/'episodes'/('ep%06d.json'%ep)
                if path.exists():
                    saved=read(path); result=saved['result']
                    for k,a in agents.items():
                        a.explore.bit_generator.state=saved['exploration_after'][k]['rng']; a.z=saved['exploration_after'][k]['z']
                else:
                    result=runtime.episode(cfg,seeds['training'][ep-1],agents,ep,calibration,
                        run/'stderr'/('ep%06d.log'%ep),run/'native_context.json')
                    write(path,{'result':result,'exploration_after':{
                        k:{'rng':a.explore.bit_generator.state,'z':a.z} for k,a in agents.items()}})
                diagnostics=process_episode(agents,result,ep,cfg)
                path=run/'learning'/('ep%06d.json'%ep)
                if path.exists():
                    if not same_learning_result(read(path),diagnostics): raise RuntimeError('PC4 recovery gradients differ')
                else: write(path,diagnostics)
                if ep%16==0 or ep==1:
                    print('PC4 episode %d/%d J=%.5f replay B/K=%d/%d updates=%d/%d'%(
                        ep,maximum,diagnostics['J'],agents['B'].replay.size,agents['K'].replay.size,
                        agents['B'].updates,agents['K'].updates),flush=True)
                if ep%64==0 or ep==maximum:
                    save_checkpoint(run/'checkpoints'/('ep%06d.pt'%ep),ep,agents,cfg,seeds)
                    if ep>=128: checkpoint_review(run,ep,agents,cfg,seeds,frozen,protocol)
            write(run/'review.json',{'last_episode':maximum,'formal_updates':{k:a.updates for k,a in agents.items()},
                'status':'bounded_batch_complete_review_before_continuing','not_finalized':True},replace=True)
            print('PC4 bounded batch complete:',run/'review.json',flush=True)
        except BaseException:
            directory=run/'interruptions'; directory.mkdir(exist_ok=True)
            write(directory/('event%03d.json'%len(list(directory.glob('event*.json')))),
                {'traceback':traceback.format_exc(),'last_checkpoint':str(sorted((run/'checkpoints').glob('ep*.pt'))[-1])})
            raise
    return run


def checkpoint_review(run,ep,agents,cfg,seeds,frozen,protocol):
    name='ep%06d'%ep; table=run/'exports'/(name+'.bin')
    existing=run/'candidates'/(name+'.json')
    if existing.exists():
        tables.validate_identity(table,cfg)
        return read(existing)
    if not table.exists():
        if ep==0:
            source=diagnostic_source(cfg,'ep0')
            if not same_policy_specification(cfg,config(source/'config.json')):
                raise RuntimeError('Fresh Actor diagnostic identity differs')
            linked_table(source/'policy.bin',table,cfg,'untrained_ep0_actor',
                {'episode':0,'source_table':str(source/'policy.bin'),'initialization_streams':seeds['streams']})
        elif ep==128 and all(a.updates==0 for a in agents.values()):
            initial=torch.load(run/'checkpoints/ep000000.pt',map_location='cpu',weights_only=False)
            for k,a in agents.items():
                assert_checkpoint_equal(a.actor.state_dict(),initial['agents'][k]['actor'])
            linked_table(run/'exports/ep000000.bin',table,cfg,'warmup_checkpoint_no_gradient_updates',
                {'episode':128,'exact_Actor_state_equal_ep0':True})
        else:
            print('Export PC4:',ep,flush=True); tables.export(table,agents,cfg,ep)
    validation=run/'exports'/(name+'.validation.json')
    if not validation.exists():
        observations=[]; Krows=[]
        for path in reversed(sorted((run/'episodes').glob('ep*.json'))):
            decisions=read(path)['result']['trace']
            observations.extend(d['observation'] for d in decisions)
            Krows.extend(d for d in decisions if d['kind']=='K')
            if len(observations)>=20000: break
        report={'uniform':tables.validate(table,agents,cfg),
            'recent_actual_observations':tables.validate(table,agents,cfg,observations[:20000])}
        if Krows:
            Krows=Krows[:20000]
            obs=np.asarray([d['observation'] for d in Krows]); stats=np.asarray([d['statistics'] for d in Krows])
            values=np.asarray(run_json([BUILD/'paper_training_worker','--lookup',table],obs.tolist()))[:,1]
            with torch.no_grad(): direct=agents['K'].actor(torch.from_numpy(agents['K'].state(obs))).numpy().reshape(-1)
            scale=cfg['planner']['rgg_eta']*np.e*(1+1/cfg['scene']['dimensions'])*np.log(np.maximum(2,stats[:,0]))
            report['K_request_different_rate_actual_q']=float(np.mean(
                np.minimum(np.ceil(scale*values),stats[:,4])!=np.minimum(np.ceil(scale*direct),stats[:,4])))
        write(validation,report)
    if ep==0:
        metrics=reuse_diagnostic(cfg,'ep0',table,run/'development'/name,protocol)
    elif ep==128 and all(a.updates==0 for a in agents.values()):
        metrics=read(run/'candidates/ep000000.json')['metrics']
        if sha(table)!=metrics['identity']['table_sha256']: raise RuntimeError('Warmup Actor weights changed')
        write_once(run/'development'/name/'results.json',metrics)
        write_once(run/'development'/name/'reuse.json',{'source':str(run/'development/ep000000'),
            'reason':'identical Actor tensors and table bytes, zero gradient updates',
            'additional_planning_runs':0,'not_new_performance_evidence':True})
    else:
        metrics=native_panel(cfg,frozen,table,run/'development'/name,
            protocol['development_root'],cfg['experiment']['development_seeds'])
    health={}
    for k,a in agents.items():
        if a.replay.size:
            health[k]=diagnostic_health(a)
            obs=np.random.default_rng(515).uniform(size=(2000,3))
            with torch.no_grad(): action=a.actor(torch.from_numpy(a.state(obs))).numpy().reshape(-1)
            health[k]['uniform_action_quantiles']=np.quantile(action,[0,.1,.5,.9,1]).tolist()
        else: health[k]={'updates':0}
    candidate={'episode':ep,'table':str(table),'checkpoint':str(run/'checkpoints'/(name+'.pt')),
        'metrics':metrics,'curves':curves(metrics,cfg),'health':health}
    write_once(run/'candidates'/(name+'.json'),candidate)
    print('PC4 checkpoint',ep,':',candidate['curves'],'health:',health,flush=True)
    return candidate


def finish(run,cfg,frozen,protocol):
    candidates=[read(p) for p in sorted((run/'candidates').glob('ep*.json')) if read(p)['episode']>128]
    if not candidates: raise RuntimeError('No trained PC4 checkpoint to lock')
    remaining=[c for c in candidates if not any(o is not c and evaluation.dominates(
        o['metrics']['FLIT'],c['metrics']['FLIT'],cfg['scene']['maxTime']) for o in candidates)]
    selected=max(remaining,key=lambda c:rank(c['metrics']))
    selected['pareto_remaining_episodes']=[c['episode'] for c in remaining]
    selected_path=run/'selected.json'
    if selected_path.exists(): selected=read(selected_path)
    else: write(selected_path,selected)
    write_once(run/'test_plan.json',{'selected_episode':selected['episode'],
        'table':selected['table'],'table_sha256':sha(selected['table']),
        'metadata_sha256':sha(selected['table']+'.json'),
        'test_root':protocol['test_root'],'selection_locked_before_test':True,
        'runs_per_planner':cfg['experiment']['independent_test_seeds'],
        'selected_algorithms':['EIT','FIT','FLIT'],'controls_algorithms':['FLIT'],
        'final_benchmark':'user original daily entry'})
    test=native_panel(cfg,frozen,selected['table'],run/'independent_test/selected',
        protocol['test_root'],cfg['experiment']['independent_test_seeds'])
    controls={}
    for label,table in [('ep0',run/'exports/ep000000.bin'),('fixed110_9',run/'exports/fixed110_9.bin'),
                        ('boundary200_3',run/'exports/boundary200_3.bin')]:
        metrics=native_panel(cfg,frozen,table,run/'independent_test'/label,
            protocol['test_root'],cfg['experiment']['independent_test_seeds'],algorithms=('FLIT',))
        controls[label]=curves(metrics,cfg)
    # Complete, explicit request for the user's final report, without changing PA8 defaults.
    request=copy.deepcopy(frozen['source']); request['planner']=copy.deepcopy(frozen['planners'])
    request['planner']['default_FLITSTAR']['tensorFile']=selected['table']
    request['experiment'].update(planners=['defaultEITstar','defaultFITstar','default_FLITSTAR'],
        numRuns=100,baseDirectory=str(ROOT/'ompl/pdt/build-fuzzy/benchmarks'),validatePaths=True,skipReport=False,
        loadDefaultPlannerConfig=False,loadDefaultContextConfig=False,loadDefaultObjectiveConfig=False,
        loadDefaultReportConfig=False)
    for key in ('seed','ddpgSeeds','ddpgRuntime','ddpgFixed'): request['experiment'].pop(key,None)
    write_once(run/'benchmark_pc4.json',request)
    summary={'selected_episode':selected['episode'],'table':selected['table'],
        'table_sha256':sha(selected['table']),'metadata_sha256':sha(selected['table']+'.json'),
        'development':selected['curves'],'independent_test':curves(test,cfg),
        'independent_controls':controls,'completed_episodes':max(int(p.stem[2:]) for p in (run/'learning').glob('ep*.json')),
        'training_planner':cfg['planner'],'deployment_planner':cfg['planner'],
        'control_panel_scope':'FLIT-only complete panels; not paired with selected three-planner panel',
        'final_visual_acceptance':'pending_user_benchmark','benchmark_request':str(run/'benchmark_pc4.json'),
        'preserved':check_preserved()}
    write_once(run/'complete.json',summary)
    write(run/'review.json',{'last_episode':summary['completed_episodes'],
        'selected_episode':selected['episode'],'not_finalized':False,
        'status':'model_locked_independent_test_complete',
        'final_visual_acceptance':'pending_user_benchmark'},replace=True)
    print('PC4 training completed; model locked:',summary,flush=True)
    return run
