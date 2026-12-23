"""Build and bounded pre-training verification. No formal learning loop."""
import copy
import datetime
import json
import os
from pathlib import Path
import platform
import subprocess
import traceback

import numpy as np
import torch

from . import evaluation, objective, runtime, tables
from .common import BASE, BUILD, ROOT, config, environment, identity, panels, read, run_json, sha, timing_lock, write
from .training import agents_from, load_checkpoint, save_checkpoint


def hardware():
    cpu=[line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')]
    return {'platform':platform.platform(),'cpu':cpu[0] if cpu else platform.processor(),'cpu_count':os.cpu_count(),
            'cpu_affinity':sorted(os.sched_getaffinity(0)),'python':platform.python_version(),
            'torch':torch.__version__,'numpy':np.__version__,'threads':1}


def synthetic_report(cfg, frozen, directory):
    """Exercise original report-only code on clearly labeled synthetic CSV data."""
    directory=Path(directory); directory.mkdir()
    raw=directory/'synthetic_raw.csv'
    with raw.open('x') as f:
        for i in range(100):
            for key,offset in (('EIT',0),('FIT',.001),('FLIT',.002)):
                name=evaluation.NAMES[key]
                t=.02+.0002*i+offset
                f.write(name+', 0, %.17g, 0.6\n'%t)
                f.write(name+', inf, %.17g, %.17g\n'%(1.4+.002*i,1.0+.001*i))
    req=evaluation.request(cfg,frozen,list(range(1,101)),None,directory/'unused',('EIT','FIT','FLIT'),report=True)
    req['experiment'].update(name='SYNTHETIC_FORMAT_TEST_NO_PLANNING',experimentDirectory=str(directory),results=[str(raw)])
    for definition in req['planner'].values():
        definition['report']['name']+=' SYNTHETIC'
    req['report']['automaticCompilation']=True
    write(directory/'config.json',req)
    binary=BUILD/'benchmark_report'
    with (directory/'report_only.log').open('x') as log:
        result=subprocess.run([str(binary),'-c',str(directory/'config.json')],cwd=ROOT/'ompl/pdt/build-fuzzy',
                              env=environment(),stdout=log,stderr=subprocess.STDOUT,timeout=180)
    if result.returncode or not (directory/'report.pdf').exists():
        raise RuntimeError('Original report-only pipeline failed; inspect '+str(directory/'report_only.log'))
    return {'kind':'synthetic_format_test_only','planner_executed':False,'pdf':str(directory/'report.pdf'),
            'pdf_sha256':sha(directory/'report.pdf'),'not_a_performance_result':True}


def preflight():
    cfg=config(); torch.set_num_threads(1)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    evidence=BASE/'review'/('runtime_'+stamp); evidence.mkdir()
    write(evidence/'config.json',cfg)
    print('Preflight evidence:',evidence,flush=True)
    try:
        with (evidence/'build.log').open('x') as log:
            subprocess.run(['cmake','-S',str(BASE),'-B',str(BUILD),'-DCMAKE_BUILD_TYPE=Release'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run(['cmake','--build',str(BUILD),'-j','2'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        with (evidence/'tests.log').open('x') as log:
            subprocess.run(['python3','-m','unittest','discover','-s','ddpg_training/tests','-v'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        verified_identity=identity()
        # A spatially varying affine fixture tests the eight-corner interpolation,
        # including endpoints. It is not a model or a planning performance result.
        fixture=evidence/'calibration_affine.bin'
        axis=np.arange(tables.N,dtype=np.float64)/(tables.N-1)
        with fixture.open('xb') as f:
            tables._header(f)
            (20+180*(.2*axis[:,None,None]+.3*axis[None,:,None]+.5*axis[None,None,:])).astype('<f4').tofile(f)
            (3+12*(.7*axis[:,None,None]+.2*axis[None,:,None]+.1*axis[None,None,:])).astype('<f4').tofile(f)
        tables.metadata(fixture,cfg,'calibration_fixture_not_model')
        probes=np.vstack((np.random.default_rng(11).uniform(size=(20000,3)),np.asarray([[0,0,0],[1,1,1],[0,1,.5],[1,0,1]])))
        native=np.asarray(run_json([BUILD/'paper_training_worker','--lookup',fixture],probes.tolist()))
        expected=np.column_stack((20+180*(probes@np.array([.2,.3,.5])),3+12*(probes@np.array([.7,.2,.1]))))
        error=np.max(np.abs(native-expected),axis=0)
        if error[0]>2e-5 or error[1]>2e-6: raise RuntimeError('Native trilinear interpolation is incorrect')
        print('Native affine interpolation checked on 20004 inputs.',flush=True)
        with timing_lock():
            calibration=run_json([BUILD/'paper_training_worker','--calibrate',fixture])
            calibration.update(hardware=hardware(),worker_sha256=sha(BUILD/'paper_training_worker'),
                               fixture_sha256=sha(fixture),measured_before_any_planning_collection=True)
            write(evidence/'calibration.json',calibration)
            seeds=panels(cfg,20261114); write(evidence/'seeds.json',seeds)
            frozen=evaluation.freeze_benchmark(cfg); write(evidence/'benchmark_snapshot.json',frozen)
            write(evidence/'native_context.json',frozen['source'])
            agents=agents_from(cfg,seeds)
            save_checkpoint(evidence/'ep0.pt',0,agents,cfg,seeds)
            # A real disk round-trip, with empty replay, before any policy use.
            restored=agents_from(cfg,seeds); load_checkpoint(evidence/'ep0.pt',restored,cfg,seeds)
            for k in agents:
                for p,q in zip(agents[k].actor.parameters(),restored[k].actor.parameters()):
                    torch.testing.assert_close(p,q,rtol=0,atol=0)
            del restored
            table=evidence/'ep0.bin'
            print('Exporting fresh ep0 B/K tables (201 cubed each).',flush=True)
            tables.export(table,agents,cfg,0)
            uniform=tables.validate(table,agents,cfg)
            write(evidence/'ep0_uniform_validation.json',uniform)
            print('Fresh model native lookup validation:',uniform,flush=True)
            results=[]; smoke=[]
            for index in range(4):
                explore=index in (1,2)
                result=runtime.episode(cfg,seeds['training'][index],agents,1,calibration,
                    evidence/('episode_%d.stderr.log'%index),evidence/'native_context.json',explore=explore)
                write(evidence/('episode_%d.json'%index),result)
                rows=objective.transitions(result,cfg)
                if result['K_calls']!=result['NN_calls']: raise RuntimeError('K decision/cache accounting mismatch')
                for decision in result['trace']:
                    obs=decision['observation']; stats=decision['statistics']
                    if len(obs)!=3 or len(stats)!=5: raise RuntimeError('Wrong observation protocol shape')
                    if stats[0]<0 or stats[1]<0 or not all(0<=v<=1 for v in obs): raise RuntimeError('Invalid sample statistics')
                first_query=result['trace'][0] if result['trace'] else None
                if first_query and (first_query['kind']!='K' or first_query['statistics'][0]!=200):
                    raise RuntimeError('Initial fixed batch/endpoints/query ordering differs from specification')
                item={'index':index,'mode':'uniform_warmup' if explore else 'fresh_actor',
                    'B_calls':result['B_calls'],'K_calls':result['K_calls'],'NN_calls':result['NN_calls'],
                    'neighbor_cache_hits':result['neighbor_cache_hits'],'J':objective.score(result['solutions'],cfg),
                    'solutions_within_budget':len(objective.solutions(result['solutions'],cfg)),
                    'active_seconds':result['time'],'wall_seconds':result['wall_seconds'],
                    'observation_seconds':result['observation_seconds'],
                    'successful_intervals':{k:sum(r['successful_followup'] for r in rows[k]) for k in rows}}
                smoke.append(item); results.append(result)
                print('Isolated smoke:',item,flush=True)
            req={'scene':cfg['scene'],'planner':cfg['planner'],'mode':'native','seed':seeds['training'][4],
                 'table':str(table),'native_context_config':str(evidence/'native_context.json'),'trace':True}
            native=run_json([BUILD/'paper_training_worker'],req)
            write(evidence/'native_worker_episode.json',native)
            objective.transitions(native,cfg)
            # One run per planner tests the real PDT recording/budget path, not performance.
            comparison=evaluation.evaluate(cfg,frozen,[seeds['development'][0]],table,evidence/'native_benchmark',
                                           agents=agents,algorithms=('EIT','FIT','FLIT'))
            smoke_count=4+1+3
            if smoke_count>cfg['experiment']['isolated_smoke_episodes_max']: raise RuntimeError('Smoke budget exceeded')
            if any(a.updates or a.replay.size for a in agents.values()): raise RuntimeError('Smoke data leaked into learning')
            success_counts={k:sum(item['successful_intervals'][k] for item in smoke) for k in ('B','K')}
            if not all(success_counts.values()):
                raise RuntimeError('At least one controller has no successful action interval in the finite smoke check; inspect before formal training')
            all_obs=[d['observation'] for r in results+[native] for d in r['trace']]
            collected_validation=tables.validate(table,agents,cfg,all_obs)
            report_check=synthetic_report(cfg,frozen,evidence/'synthetic_report_only')
            result={'ready_for_user_training':True,'formal_training_started':False,'formal_episodes':0,
                'gradient_updates_on_planning_data':0,'planning_smoke_episodes':smoke_count,
                'smoke':smoke,'successful_action_intervals':success_counts,
                'uniform_table_validation':uniform,'collected_table_validation':collected_validation,
                'native_benchmark_planners_checked':['EIT','FIT','FLIT'],'synthetic_report_only':report_check,
                'affine_interpolation_max_error':error.tolist(),'performance_claim':None,
                'evidence_directory':str(evidence),'calibration_file':str(evidence/'calibration.json'),
                'calibration_sha256':sha(evidence/'calibration.json'),'identity':verified_identity,
                'native_options_without_FLIT_setters':['repairFactor','repairReverseSearchTreeUponCollisionDetection',
                    'collisionDetectionOnReverseSearch','resetSuboptimalityFactorOnEveryApproximation'],
                'option_note':'These inherited JSON fields do not configure FLIT; its reviewed existing search/repair mechanism is retained.'}
        # Exercise the original daily dispatch without starting another planner.
        dispatch_req=evaluation.request(cfg,frozen,[1],table,evidence/'dispatch_unused')
        write(evidence/'dispatch_check.json',dispatch_req)
        with (evidence/'dispatch_runtime.log').open('x') as log:
            subprocess.run([str(ROOT/'ompl/pdt/build-fuzzy/bin/paper_benchmark'),'-c',str(evidence/'dispatch_check.json'),'--print-runtime'],
                cwd=ROOT,env=environment(),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=30)
        if identity()!=verified_identity: raise RuntimeError('Sources changed during preflight; rerun the affected checks')
        write(evidence/'result.json',result)
        write(BUILD/'readiness.json',result,replace=True)
        print('Preflight passed. Formal training has not started.',flush=True)
        print('User command: bash ddpg_training/run.sh train',flush=True)
        return result
    except BaseException as error:
        write(evidence/'failure.json',{'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc(),
                                     'formal_training_started':False})
        raise


def finish_existing(path):
    """Verify the already-collected eight runs after the diagnostic-unit fix.

    Old CSV/JSON/models stay immutable. The timestamp correction is checked
    against PDT's original seconds-valued CSV, never inferred from performance.
    This recovery path launches no planner and cannot extend the smoke budget.
    """
    import csv
    import math
    evidence=Path(path).resolve(); cfg=config()
    if read(evidence/'config.json')!=cfg: raise RuntimeError('Saved smoke specification changed')
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')
    completed=[p for p in sorted(evidence.glob('verification_*')) if (p/'synthetic_report_only/report.pdf').exists()
               and (p/'native_units_correction.json').exists()]
    verification=completed[-1] if completed else evidence/('verification_'+stamp)
    verification.mkdir(exist_ok=True)
    with (verification/('tests_'+stamp+'.log')).open('x') as log:
        subprocess.run(['python3','-m','unittest','discover','-s','ddpg_training/tests','-v'],cwd=ROOT,
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    verified_identity=identity()
    clock=run_json([BUILD/'paper_training_worker','--clock-test'])
    if not all(math.isclose(value,.6,abs_tol=1e-15) for value in clock.values()):
        raise RuntimeError('Native duration serialization check failed')
    seeds=read(evidence/'seeds.json'); frozen=read(evidence/'benchmark_snapshot.json')
    agents=agents_from(cfg,seeds); load_checkpoint(evidence/'ep0.pt',agents,cfg,seeds)
    table=verification/'ep0.bin'; fixture=verification/'calibration_affine.bin'
    for old,new,role in ((evidence/'ep0.bin',table,'untrained_ep0_actor'),
                         (evidence/'calibration_affine.bin',fixture,'calibration_fixture_not_model')):
        oldmeta=read(str(old)+'.json')
        if sha(old)!=oldmeta['table_sha256']: raise RuntimeError('Original verification tensor changed')
        if not new.exists():
            os.link(old,new)
            tables.metadata(new,cfg,role,{'unchanged_source_table':str(old),
                'runtime_revision':'Corrected diagnostic duration serialization and report compiler only; search/observation/action behavior unchanged'})
        else: tables.validate_identity(new,cfg)
    with timing_lock():
        if (verification/'calibration.json').exists():
            calibration=read(verification/'calibration.json')
            if calibration['worker_sha256']!=sha(BUILD/'paper_training_worker') or calibration['hardware']!=hardware():
                raise RuntimeError('Saved calibration identity changed')
        else:
            calibration=run_json([BUILD/'paper_training_worker','--calibrate',fixture])
            calibration.update(hardware=hardware(),worker_sha256=sha(BUILD/'paper_training_worker'),
                fixture_sha256=sha(fixture),measured_before_formal_collection=True,
                earlier_smoke_calibration=str(evidence/'calibration.json'))
            write(verification/'calibration.json',calibration)
        uniform=tables.validate(table,agents,cfg)
        results=[read(evidence/('episode_%d.json'%i)) for i in range(4)]
        native=read(evidence/'native_worker_episode.json')
        smoke=[]; successes={'B':0,'K':0}
        for i,result in enumerate(results):
            rows=objective.transitions(result,cfg)
            if result['K_calls']!=result['NN_calls']: raise RuntimeError('K cache accounting mismatch')
            first=next((r['time'] for r in result['solutions'] if r['time']<=.6),None)
            count={k:sum(r['successful_followup'] for r in rows[k]) for k in rows}
            for k in count: successes[k]+=count[k]
            smoke.append({'index':i,'B_calls':result['B_calls'],'K_calls':result['K_calls'],
                'neighbor_cache_hits':result['neighbor_cache_hits'],'successful_intervals':count,
                'B_actions_before_first_solution':sum(r['time']<first for r in rows['B']) if first else len(rows['B']),
                'active_seconds':result['time'],'wall_seconds':result['wall_seconds'],
                'observation_seconds':result['observation_seconds'],'J':objective.score(result['solutions'],cfg)})
        objective.transitions(native,cfg)
        if not all(successes.values()): raise RuntimeError('A branch lacks successful followup experience')
        native_path=next((evidence/'native_benchmark/native').glob('*/ddpg_records.jsonl'))
        csv_path=next((evidence/'native_benchmark/native').glob('*/raw/results_0.csv'))
        with csv_path.open() as f: csvrows=list(csv.reader(f))
        expected={}
        for times,costs in zip(csvrows[::2],csvrows[1::2]):
            expected[times[0]]=[(float(t),float(c)) for t,c in zip(times[1:],costs[1:])]
        corrected=[]
        for original in map(json.loads,native_path.read_text().splitlines()):
            row=copy.deepcopy(original)
            # Only this known failed preflight version wrote raw times in ns.
            if not row['raw'] or row['raw'][0][0]<1000: raise RuntimeError('Unexpected source units; refuse an implicit correction')
            row['raw']=[[t/1e9,c] for t,c in row['raw']]
            row['actual_seconds']/=1e9
            normalized=evaluation.budgeted_run(row['raw'],.6)['report_records']
            csvrun=expected[row['planner']]
            if len(normalized)!=len(csvrun): raise RuntimeError('PDT CSV/diagnostic record count differs')
            for (t,c),(et,ec) in zip(normalized,csvrun):
                if not math.isclose(t,et,abs_tol=1e-12) or not math.isclose(math.inf if c is None else c,ec,abs_tol=1e-12):
                    raise RuntimeError('Corrected units do not match the original PDT CSV')
            corrected.append(row)
        if len(corrected)!=3 or len({r['planner'] for r in corrected})!=3:
            raise RuntimeError('Expected three complete original native planner runs')
        correction={'source':str(native_path),'source_sha256':sha(native_path),
            'original_PDT_seconds_csv':str(csv_path),'csv_sha256':sha(csv_path),'conversion':'time_ns / 1e9',
            'all_budgeted_records_match_original_csv':True,'rows':corrected,'additional_planner_runs':0}
        if not (verification/'native_units_correction.json').exists(): write(verification/'native_units_correction.json',correction)
        elif read(verification/'native_units_correction.json')!=correction: raise RuntimeError('Stored correction evidence changed')
        summary_dir=verification/'native_benchmark_corrected'; summary_dir.mkdir(exist_ok=True)
        if not (summary_dir/'results.json').exists():
            evaluation.summarize(cfg,[seeds['development'][0]],table,corrected,summary_dir,
                                 agents=agents,algorithms=('EIT','FIT','FLIT'))
        collected=tables.validate(table,agents,cfg,[d['observation'] for r in results+[native] for d in r['trace']])
        pdf=verification/'synthetic_report_only/report.pdf'
        if pdf.exists():
            if not pdf.read_bytes().startswith(b'%PDF-'): raise RuntimeError('Invalid report PDF')
            report_check={'kind':'synthetic_format_test_only','planner_executed':False,
                          'pdf':str(pdf),'pdf_sha256':sha(pdf),'not_a_performance_result':True}
        else: report_check=synthetic_report(cfg,frozen,verification/'synthetic_report_only')
    request=evaluation.request(cfg,frozen,[1],table,verification/'unused')
    if not (verification/'dispatch_check.json').exists(): write(verification/'dispatch_check.json',request)
    dispatch=subprocess.run([str(ROOT/'ompl/pdt/build-fuzzy/bin/paper_benchmark'),'-c',str(verification/'dispatch_check.json'),'--print-runtime'],
        cwd=ROOT,env=environment(),capture_output=True,text=True,check=True,timeout=30)
    if dispatch.stdout.strip()!=str(BUILD/'paper_benchmark'): raise RuntimeError('Daily entry selected the wrong runtime')
    write(verification/('dispatch_'+stamp+'.json'),{'selected_runtime':dispatch.stdout.strip(),'planner_executed':False})
    result={'ready_for_user_training':True,'formal_training_started':False,'formal_episodes':0,
        'gradient_updates_on_planning_data':0,'planning_smoke_episodes':8,'additional_planning_for_repair':0,
        'smoke':smoke,'successful_action_intervals':successes,'uniform_table_validation':uniform,
        'collected_table_validation':collected,'native_benchmark_planners_checked':['EIT','FIT','FLIT'],
        'original_PDT_CSV_agreement':'all records verified','native_clock_test':clock,
        'synthetic_report_only':report_check,'performance_claim':None,'evidence_directory':str(verification),
        'original_smoke_evidence':str(evidence),'calibration_file':str(verification/'calibration.json'),
        'calibration_sha256':sha(verification/'calibration.json'),'identity':verified_identity,
        'native_options_without_FLIT_setters':['repairFactor','repairReverseSearchTreeUponCollisionDetection',
            'collisionDetectionOnReverseSearch','resetSuboptimalityFactorOnEveryApproximation'],
        'option_note':'Inherited fields have no FLIT setters; the reviewed existing search/repair behavior is retained.'}
    result_file=verification/'result.json' if not (verification/'result.json').exists() else verification/('result_'+stamp+'.json')
    if identity()!=verified_identity: raise RuntimeError('Sources changed during verification; rerun the affected checks')
    write(result_file,result)
    write(BUILD/'readiness.json',result,replace=True)
    print('Pre-training verification complete. Actual smoke runs: 8. Formal training: 0.',flush=True)
    print('Evidence:',verification,flush=True)
    print('User command: bash ddpg_training/run.sh train',flush=True)
    return result
