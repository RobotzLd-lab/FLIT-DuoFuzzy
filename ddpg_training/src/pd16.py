"""Independent PD16 training; daily benchmark files remain user controlled."""
import argparse
import copy
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
import torch

from . import pc4, evaluation, native_evaluation, runtime, tables
from .common import BASE, BUILD, ROOT, config, digest, environment, identity, panels, read, run_json, sha, timing_lock, write
from .preflight import hardware
from .training import agents_from, load_checkpoint, process_episode, save_checkpoint, same_learning_result

REVIEW = BASE/'review/pd16_20261115'
RUN = BASE/'runs/pd16_ddpg_v1'
CONFIG = BASE/'configs/pd16_fuzzy_ddpg_v1.json'
SELECTED_CONFIG = BASE/'configs/pd16_fuzzy_ddpg_v1_selected.json'


def preserved():
    daily = {}
    for path, expected in read(REVIEW/'registration.json')['preserved'].items():
        actual = sha(ROOT/path)
        if path.startswith('ompl/pdt/parameters/'):
            daily[path] = actual
        if actual != expected:
            snapshot = REVIEW/'daily_snapshots'/path
            if snapshot.is_file() and sha(snapshot)==expected and read(ROOT/path)==read(snapshot):
                continue  # Keep harmless editor formatting changes without rewriting the file.
            if path.startswith('ompl/pdt/parameters/'):
                # Daily files belong to the user. Timed panels use the frozen run snapshot.
                evidence = REVIEW/'concurrent_daily_edits'/actual
                if not evidence.exists():
                    evidence.mkdir(parents=True)
                    shutil.copy2(ROOT/path,evidence/Path(path).name)
                    write(evidence/'audit.json',{'path':path,'registered_sha256':expected,
                        'current_sha256':actual,'preserved_user_edit':True,
                        'evaluation_uses_frozen_run_snapshot':True})
                continue
            raise RuntimeError('Previously deployed file changed: '+path)
    return {'registered_models_and_runtime_unchanged':True,'current_daily_sha256':daily,
            'daily_configuration_ownership':'user; frozen evaluation inputs are separate'}


def protocol(cfg):
    path = REVIEW/'protocol.json'
    if not path.exists():
        roots = read(REVIEW/'registration.json')['roots']
        write(path, {'seeds': panels(cfg, read(REVIEW/'registration.json')['training_master']), 'diagnostic_root': roots[2],
                     'development_root': roots[3], 'test_root': roots[4],
                     'secondary_development_root': roots[5],
                     'fresh_initialization': True, 'final_benchmark': 'user',
                     'independent_test_locked_until_selection': True})
    return read(path)


def screen_rank(metrics):
    runs = metrics['FLIT']['runs']
    times = sorted(r['first_solution_seconds'] if r['first_solution_seconds'] is not None
                   else math.inf for r in runs)
    quantiles = [times[math.ceil(p*len(times))-1] for p in (.2,.3,.4,.5,.6,.7,.8,.9)]
    elapsed = sum(quantiles)
    return (metrics['FLIT']['successes'], -elapsed if math.isfinite(elapsed) else -1e300, metrics['FLIT']['mean_J'],
            -(metrics['FLIT']['final_cost_median'] or math.inf))


def prepare():
    cfg = config(CONFIG)
    registered = protocol(cfg)
    agents = agents_from(cfg, registered['seeds'])
    with timing_lock():
        initial = REVIEW/'diagnostics/initial.bin'
        if not initial.exists():
            tables.export(initial, agents, cfg, 0)
        records = []
        for batch, checks in read(REVIEW/'registration.json')['training_screen']:
            variant = copy.deepcopy(cfg)
            variant['planner'].update(initialBatchSize=batch, numInitialCollisionChecks=checks)
            directory = REVIEW/'diagnostics'/('B%d_C%d' % (batch, checks))
            table = pc4.linked_table(initial, directory/'policy.bin', variant,
                                     'untrained_deployment_parameter_diagnostic', {'episode': 0})
            pc4.write_once(directory/'config.json', variant)
            metrics = pc4.native_panel(variant, evaluation.freeze_benchmark(variant), table,
                directory/'screen', registered['diagnostic_root'], 8, algorithms=('FLIT',))
            records.append({'directory': str(directory), 'planner': variant['planner'],
                            'rank': list(screen_rank(metrics)), 'curves': pc4.curves(metrics, variant)})
            print('PD16 SCREEN', batch, checks, records[-1]['curves'], flush=True)
        # All candidates see the same registered stream; no independent test is read here.
        chosen = max(records, key=lambda item: tuple(item['rank']))
        cfg['planner'] = chosen['planner']
        pc4.write_once(SELECTED_CONFIG, cfg)
        pc4.write_once(REVIEW/'diagnostics/selection.json', {
            'records': records, 'planner': cfg['planner'],
            'basis': 'all 8 runs; success count, eight first-solution quantiles, then trajectory quality'})
        RUN.mkdir(exist_ok=True)
        pc4.write_once(RUN/'config.json', cfg)
        pc4.write_once(RUN/'seeds.json', registered['seeds'])
        frozen = evaluation.freeze_benchmark(cfg)
        pc4.write_once(RUN/'benchmark_snapshot.json', frozen)
        pc4.write_once(RUN/'native_context.json', frozen['source'])
        table = pc4.linked_table(initial, RUN/'exports/ep000000.bin', cfg,
                                 'untrained_ep0_actor', {'episode': 0})
        validate = tables.validate(table, agents, cfg)
        pc4.write_once(RUN/'exports/ep000000.validation.json', {'uniform': validate})
        evidence = REVIEW/'preflight'
        evidence.mkdir(exist_ok=True)
        calibration = run_json([BUILD/'paper_training_worker', '--calibrate', table])
        calibration.update(hardware=hardware(), worker_sha256=sha(BUILD/'paper_training_worker'),
                           native_binary_sha256=sha(native_evaluation.NATIVE))
        write(RUN/'calibration.json', calibration)
        verified = identity()
        isolated = panels(cfg, read(REVIEW/'registration.json')['training_master']+1)
        smoke_agents = agents_from(cfg, isolated)
        smoke = []
        for i in range(4):
            result = runtime.episode(cfg, isolated['training'][i], smoke_agents, 1, calibration,
                evidence/('smoke%d.log' % i), RUN/'native_context.json', explore=i in (1,2))
            write(evidence/('smoke%d.json' % i), result)
            smoke.append(pc4.check_episode(result, cfg))
        if not all(sum(row['successful_intervals'][k] for row in smoke) for k in ('B','K')):
            raise RuntimeError('PD16 smoke lacks successful B/K intervals')
        if any(a.replay.size or a.updates for a in smoke_agents.values()):
            raise RuntimeError('Isolated smoke modified training replay')
        request = dict(scene=cfg['scene'], planner=cfg['planner'], mode='native', trace=True,
                       seed=isolated['training'][4], table=str(table),
                       native_context_config=str(RUN/'native_context.json'), action_bounds={'K':[1,15]})
        native = run_json([BUILD/'paper_training_worker'], request)
        write(evidence/'native_worker.json', native)
        pc4.check_episode(native, cfg)
        scene = cfg['scene']
        probe = dict(scene=scene, planner=cfg['planner'], mode='geometry', seed=1,
            native_context_config=str(RUN/'native_context.json'),
            probe_states=[scene['start'],scene['goal']], probe_motions=[])
        geometry = run_json([BUILD/'paper_training_worker'],probe)
        write(evidence/'geometry_probe.json',{'request':probe,'result':geometry})
        if geometry['dimension'] != scene['dimensions'] or not all(geometry['states']):
            raise RuntimeError('Invalid endpoints or dimension')
        rejections = {}
        for label, change in [('dimension', {'dimensions': 4}),
                              ('volume', {'free_volume': -1.0}),
                              ('start', {'start': [-.3]+[0]*15})]:
            bad = copy.deepcopy(request)
            bad['scene'].update(change)
            process = subprocess.run([str(BUILD/'paper_training_worker')], input=json.dumps(bad),
                text=True, capture_output=True, env=environment(), cwd=ROOT, timeout=30)
            event = json.loads(process.stdout)
            if process.returncode == 0 or event.get('event') != 'error':
                raise RuntimeError('Mismatched PD16 '+label+' accepted')
            rejections[label] = event
        observations = [d['observation'] for d in native['trace']]
        validation = tables.validate(table, agents, cfg, observations)
        budget_checks = []
        for horizon in (1.,3.,6.,10.):
            req = copy.deepcopy(frozen['source'])
            req['planner'] = copy.deepcopy(frozen['planners'])
            req['planner']['default_FLITSTAR']['tensorFile'] = str(table)
            req['experiment'].update(executable='any', planners=['default_FLITSTAR'])
            for kind in ('Context','Planner','Objective','Report'):
                req['experiment']['loadDefault'+kind+'Config'] = False
            req['context'][cfg['scene']['name']]['maxTime'] = horizon
            path = evidence/('budget_%s.json' % horizon)
            write(path, req)
            process = subprocess.run([str(ROOT/'ompl/pdt/build-fuzzy/bin/learned_flit_budget_check'),
                '-c', str(path)], cwd=ROOT, env=environment(), capture_output=True, text=True, timeout=30)
            (evidence/('budget_%s.log' % horizon)).write_text(process.stdout+process.stderr)
            if process.returncode or 'BUDGET_VALIDATED' not in process.stdout:
                raise RuntimeError('PD16 evaluation budget override rejected')
            budget_checks.append(horizon)
        save_checkpoint(evidence/'roundtrip.pt', 0, agents, cfg, registered['seeds'])
        restored = agents_from(cfg, registered['seeds'])
        load_checkpoint(evidence/'roundtrip.pt', restored, cfg, registered['seeds'])
        for kind in agents:
            pc4.assert_checkpoint_equal(agents[kind].checkpoint(), restored[kind].checkpoint())
        if identity() != verified:
            raise RuntimeError('Sources changed during PD16 preflight')
        write(evidence/'result.json', {'passed': True, 'identity': verified,
            'config_sha256': digest(cfg), 'smoke': smoke, 'formal_replay_smoke_count': 0,
            'actor_warmup_updates': cfg['learning']['actor_warmup_updates_each'],
            'reward_potential': cfg['learning']['reward_potential'],
            'uniform_validation': validate, 'native_validation': validation,
            'budget_checks': budget_checks, 'rejections': rejections,
            'checkpoint_roundtrip': True, 'preserved': preserved()})
        write(RUN/'manifest.json', {'identity': verified, 'config_sha256': digest(cfg),
            'fresh_actor_critic_replay_optimizer_rng': True, 'preflight_smoke_in_replay': 0})
        for path in verified:
            if path.endswith(('.py','.cpp','.h','.inc','.sh','.json','.txt')):
                target = RUN/'source_snapshot'/path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT/path, target)
        review(0, agents, cfg, frozen, registered)
        for label, values in [('fixed110_8',(110,8)), ('fixed_best',(read(REVIEW/'geometry_decision.json')['selected']['B'],read(REVIEW/'geometry_decision.json')['selected']['psiK'])), ('boundary200_1',(200,1))]:
            table = RUN/'exports'/(label+'.bin')
            if not table.exists():
                tables.constant(table, cfg, values)
        print('PD16 PREFLIGHT PASSED', cfg['planner'], flush=True)


def pool_development(panels, cfg):
    """Recompute quantiles from all runs; never average panel percentage gains."""
    from .benchmark_metrics import pdt_median, quantile_speed_review
    combined = {}
    for kind in ('EIT','FIT','FLIT'):
        runs = [dict(row, development_panel=i) for i,panel in enumerate(panels) for row in panel[kind]['runs']]
        combined[kind] = {'runs':runs,
            'successes':sum(row['first_solution_seconds'] is not None for row in runs),
            'mean_J':float(np.mean([row['J'] for row in runs])),
            'initial_cost_median':native_evaluation.finite(pdt_median([row['initial_cost'] or math.inf for row in runs])),
            'final_cost_median':native_evaluation.finite(pdt_median([row['final_cost'] or math.inf for row in runs]))}
    combined['comparison'] = {kind:quantile_speed_review(
        [row['first_solution_seconds'] for row in combined['FLIT']['runs']],
        [row['first_solution_seconds'] for row in combined[kind]['runs']],cfg) for kind in ('FIT','EIT')}
    combined['panel_identities'] = [panel['identity'] for panel in panels]
    return combined


def review(ep, agents, cfg, frozen, registered):
    name = 'ep%06d' % ep
    path = RUN/'candidates'/(name+'.json')
    if path.exists():
        return read(path)
    table = RUN/'exports'/(name+'.bin')
    if not table.exists():
        print('PD16 EXPORT', ep, flush=True)
        tables.export(table, agents, cfg, ep)
    validation_path = RUN/'exports'/(name+'.validation.json')
    observations, k_rows = [], []
    for episode_path in reversed(sorted((RUN/'episodes').glob('ep*.json'))):
        rows = read(episode_path)['result']['trace']
        observations.extend(d['observation'] for d in rows)
        k_rows.extend(d for d in rows if d['kind']=='K')
        if len(observations)>=20000:
            break
    if ep and not validation_path.exists():
        validation = {'uniform': tables.validate(table, agents, cfg),
                      'recent_actual': tables.validate(table, agents, cfg, observations[:20000])}
        if k_rows:
            rows = k_rows[:20000]
            obs = np.asarray([d['observation'] for d in rows])
            stats = np.asarray([d['statistics'] for d in rows])
            lookup = np.asarray(run_json([BUILD/'paper_training_worker','--lookup',table],obs.tolist()))[:,1]
            with torch.no_grad():
                direct = agents['K'].actor(torch.from_numpy(agents['K'].state(obs))).numpy().reshape(-1)
            scale = cfg['planner']['rgg_eta']*np.e*(1+1/cfg['scene']['dimensions'])*np.log(np.maximum(2,stats[:,0]))
            validation['K_request_different_rate_actual_q'] = float(np.mean(
                np.minimum(np.ceil(scale*lookup),stats[:,4]) != np.minimum(np.ceil(scale*direct),stats[:,4])))
        write(validation_path, validation)
    primary = pc4.native_panel(cfg, frozen, table, RUN/'development'/name/'primary',
        registered['development_root'], cfg['experiment']['development_seeds'])
    secondary = pc4.native_panel(cfg, frozen, table, RUN/'development'/name/'secondary',
        registered['secondary_development_root'], cfg['experiment']['development_seeds'])
    metrics = pool_development([primary,secondary],cfg)
    health = {}
    for kind, agent in agents.items():
        health[kind] = pc4.diagnostic_health(agent) if agent.replay.size else {'updates': 0}
        obs = np.random.default_rng(515).uniform(size=(2000,3))
        with torch.no_grad():
            actions = agent.actor(torch.from_numpy(agent.state(obs))).numpy().reshape(-1)
        health[kind]['uniform_action_quantiles'] = np.quantile(actions,[0,.1,.5,.9,1]).tolist()
    result = {'episode': ep, 'table': str(table), 'checkpoint': str(RUN/'checkpoints'/(name+'.pt')),
              'metrics': metrics, 'curves': pc4.curves(metrics,cfg), 'health': health}
    write(path, result)
    print('PD16 REVIEW', ep, result['curves'], 'health', health, flush=True)
    return result


def train(until):
    cfg = config(SELECTED_CONFIG)
    registered = protocol(cfg)
    if identity() != read(RUN/'manifest.json')['identity']:
        raise RuntimeError('PD16 source/config/binary changed after preflight')
    if (RUN/'selected.json').exists():
        raise RuntimeError('PD16 selection is sealed; further training needs a separate run')
    preserved()
    with timing_lock():
        agents = agents_from(cfg, registered['seeds'])
        checkpoints = sorted((RUN/'checkpoints').glob('ep*.pt'))
        start = load_checkpoint(checkpoints[-1], agents, cfg, registered['seeds']) if checkpoints else 0
        if not checkpoints:
            save_checkpoint(RUN/'checkpoints/ep000000.pt', 0, agents, cfg, registered['seeds'])
        if until not in (256,384,512) or until < start:
            raise ValueError('PD16 stage must end at registered episode 256,384,512')
        frozen = read(RUN/'benchmark_snapshot.json')
        calibration = read(RUN/'calibration.json')
        if calibration['hardware'] != hardware() or calibration['worker_sha256'] != sha(BUILD/'paper_training_worker'):
            raise RuntimeError('PD16 calibrated hardware or worker changed')
        for ep in range(start+1, until+1):
            path = RUN/'episodes'/('ep%06d.json' % ep)
            if path.exists():
                saved = read(path)
                result = saved['result']
                for kind, agent in agents.items():
                    agent.explore.bit_generator.state = saved['exploration_after'][kind]['rng']
                    agent.z = saved['exploration_after'][kind]['z']
            else:
                result = runtime.episode(cfg, registered['seeds']['training'][ep-1], agents, ep,
                    calibration, RUN/'stderr'/('ep%06d.log' % ep), RUN/'native_context.json')
                write(path, {'result': result, 'exploration_after': {
                    k: {'rng': a.explore.bit_generator.state, 'z': a.z} for k,a in agents.items()}})
            if not result['valid']:
                raise RuntimeError('PD16 training produced invalid path')
            learning = process_episode(agents, result, ep, cfg)
            path = RUN/'learning'/('ep%06d.json' % ep)
            if path.exists():
                if not same_learning_result(read(path), learning):
                    raise RuntimeError('Recovered PD16 learning differs')
            else:
                write(path, learning)
            if ep%16==0 or ep==1:
                print('PD16 EPISODE',ep,'J',round(learning['J'],5),
                      'replay',{k:a.replay.size for k,a in agents.items()},
                      'updates',{k:a.updates for k,a in agents.items()},flush=True)
            if ep%64==0:
                save_checkpoint(RUN/'checkpoints'/('ep%06d.pt' % ep),ep,agents,cfg,registered['seeds'])
                if ep>=192:
                    review(ep,agents,cfg,frozen,registered)
        write(RUN/'review.json', {'last_episode':until,'updates':{k:a.updates for k,a in agents.items()},
              'status':'bounded_stage_complete_not_finalized'}, replace=True)
        print('PD16 STAGE COMPLETE', until, flush=True)


def finish():
    cfg = config(SELECTED_CONFIG)
    if identity() != read(RUN/'manifest.json')['identity']:
        raise RuntimeError('PD16 identity changed before selection')
    registered = protocol(cfg)
    with timing_lock():
        candidates = [read(p) for p in sorted((RUN/'candidates').glob('ep*.json')) if read(p)['episode']>128]
        candidates = [c for c in candidates if all(read(RUN/'learning'/('ep%06d.json'%c['episode']))['controllers'][k]['total_updates']>cfg['learning']['actor_warmup_updates_each'][k] for k in ('B','K'))]
        remaining = [c for c in candidates if not any(o is not c and evaluation.dominates(
            o['metrics']['FLIT'],c['metrics']['FLIT'],cfg['scene']['maxTime']) for o in candidates)]
        if not remaining:
            raise RuntimeError('No trained PD16 candidate available')
        selected = max(remaining,key=lambda c:pc4.rank(c['metrics']))
        if (RUN/'selected.json').exists():
            selected = read(RUN/'selected.json')
        else:
            selected['pareto_remaining_episodes'] = [c['episode'] for c in remaining]
            write(RUN/'selected.json',selected)
        pc4.write_once(RUN/'test_plan.json', {'selected_episode':selected['episode'],
            'table':selected['table'],'table_sha256':sha(selected['table']),
            'metadata_sha256':sha(selected['table']+'.json'), 'test_root':registered['test_root'],
            'selection_locked_before_test':True, 'runs_per_planner':64,
            'controls_runs_per_policy':{'ep0':64,'fixed_best':64},'selected_control_source':'main independent panel FLIT runs; no repeated selected-policy panel','control_roots':read(REVIEW/'registration.json')['control_roots'],'final_display_benchmark':'user'})
        frozen = read(RUN/'benchmark_snapshot.json')
        metrics = pc4.native_panel(cfg,frozen,selected['table'],RUN/'independent_test/selected',
                                  registered['test_root'],64)
        controls = {}
        for label,table in [('ep0',RUN/'exports/ep000000.bin'),
                            ('fixed_best',RUN/'exports/fixed_best.bin')]:
            control = pc4.native_panel(cfg,frozen,table,RUN/'independent_test'/label,
                                      read(REVIEW/'registration.json')['control_roots'][label],64,algorithms=('FLIT',))
            controls[label] = pc4.curves(control,cfg)
        request = copy.deepcopy(frozen['source'])
        request['planner'] = copy.deepcopy(frozen['planners'])
        request['planner']['default_FLITSTAR']['tensorFile'] = selected['table']
        request['experiment'].update(planners=['defaultEITstar','defaultFITstar','default_FLITSTAR'],
            numRuns=100,baseDirectory=str(ROOT/'ompl/pdt/build-fuzzy/benchmarks'),
            validatePaths=True,skipReport=False)
        for kind in ('Context','Planner','Objective','Report'):
            request['experiment']['loadDefault'+kind+'Config'] = False
        for key in ('seed','ddpgSeeds','ddpgRuntime','ddpgFixed'):
            request['experiment'].pop(key,None)
        pc4.write_once(RUN/'benchmark_pd16.json',request)
        pc4.write_once(RUN/'deployment_config.json',cfg)
        pc4.write_once(RUN/'complete.json', {'status':'trained_locked_independently_tested',
            'selected_episode':selected['episode'],'table':selected['table'],
            'model_sha256':sha(selected['table']),'test':pc4.curves(metrics,cfg),
            'controls':controls,'controls_run_counts':{'ep0':64,'fixed_best':64},'final_visual_acceptance':'pending_user_benchmark',
            'daily_entry':'cd /home/hu/ws_fuzzy/ompl/pdt/build-fuzzy; ./bin/benchmark -c ../parameters/demo/benchmark_demo.json',
            'preserved':preserved()})
        print('PD16 COMPLETE', selected['episode'],pc4.curves(metrics,cfg),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=('prepare','train','finish'))
    parser.add_argument('--until',type=int,default=256)
    args = parser.parse_args()
    if args.action=='prepare':
        prepare()
    elif args.action=='train':
        train(args.until)
    else:
        finish()
