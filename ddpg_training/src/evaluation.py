"""Original native PDT evaluation, complete curves and frozen candidate selection."""
import copy
import json
import math
from pathlib import Path
import subprocess
import numpy as np

from . import objective, tables
from .benchmark_metrics import budgeted_run, pdt_median, quantile_speed_review
from .common import ROOT, BUILD, context_fields, environment, read, run_json, write

NAMES={'FLIT':'default_FLITSTAR','FIT':'defaultFITstar','EIT':'defaultEITstar'}


def freeze_benchmark(cfg):
    source=read(ROOT/'ompl/pdt/parameters/demo/benchmark_demo.json')
    # PDT applies defaults first and the experiment file as a JSON merge patch.
    # Freeze the resolved scene rather than requiring a duplicated demo map.
    from .native_evaluation import resolve_defaults
    source=resolve_defaults(source,ROOT/'ompl/pdt/parameters/demo')
    source['experiment']['context']=cfg['scene']['name']
    scene=source['context'][cfg['scene']['name']]
    # Training specifications are explicit frozen scenes. Daily defaults may
    # later change for presentation without changing the training context.
    for key in context_fields(cfg['scene']['type']):
        scene[key]=copy.deepcopy(cfg['scene'][key])
    for key in context_fields(cfg['scene']['type']):
        if scene[key]!=cfg['scene'][key]: raise ValueError('Benchmark scene differs from training: '+key)
    definitions={}
    for key,filename in (('FLIT','default_FLITSTAR.json'),('FIT','default_fitstar.json'),('EIT','default_eitstar.json')):
        definitions[NAMES[key]]=read(ROOT/'ompl/pdt/parameters/defaults/planners'/filename)['planner'][NAMES[key]]
    flit=definitions[NAMES['FLIT']]
    flit['type']='LearnedFLITstar'
    flit['modelInterface']=cfg['deployment'].get('inference_contract','fuzzy_ddpg_v1')
    flit.pop('fuzzyModelFile',None); flit.pop('tensorFile',None); flit.pop('firstKTensorFile',None)
    flit['options'].update({k:v for k,v in cfg['planner'].items() if k not in ('rgg_eta','useMultiquery','search_initial_batch_before_adaptive_resampling')})
    flit['options'].update(useAdaptiveBatchSize=True,trainningModeOn=False,useOptimizedDeployment=False,
                          learnedKAfterFirstSolution=False,paperBiasBeforeFirstSolution=False,useExpandedBatchPolicy=False)
    return {'source':source,'planners':definitions}


def request(cfg, frozen, seeds, table, directory, algorithms=('FLIT',), fixed=False, report=False):
    result=copy.deepcopy(frozen['source'])
    result['experiment'].update(planners=[NAMES[k] for k in algorithms],numRuns=len(seeds),
        ddpgSeeds=list(seeds),seed=int(seeds[0]),baseDirectory=str(Path(directory).resolve()),
        skipReport=not report,loadDefaultPlannerConfig=False,loadDefaultContextConfig=False,
        loadDefaultReportConfig=False,loadDefaultObjectiveConfig=False,validatePaths=True,
        logFrequency=cfg['benchmark_measurement']['nominal_log_frequency_hz'],ddpgFixed=fixed,ddpgRuntime=True)
    result['planner']=copy.deepcopy(frozen['planners'])
    if table is not None: result['planner'][NAMES['FLIT']]['tensorFile']=str(Path(table).resolve())
    result.setdefault('statistics',{}).setdefault('initialSolutions',{}).setdefault('numDurationBins',100)
    result.setdefault('log',{})['level']='warn'
    return result


def evaluate(cfg, frozen, seeds, table, directory, agents=None, algorithms=('FLIT',), fixed=False):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    if 'FLIT' in algorithms:
        tables.validate_identity(table,cfg)
    req=request(cfg,frozen,seeds,table,directory/'native',algorithms,fixed)
    if (directory/'request.json').exists():
        if read(directory/'request.json')!=req: raise RuntimeError('Evaluation request changed during resume')
    else: write(directory/'request.json',req)
    def saved_rows():
        paths=list((directory/'native').glob('*/ddpg_records.jsonl'))
        paths+=list((directory/'recovery').glob('*/native/*/ddpg_records.jsonl'))
        rows=[]
        for path in paths:
            for line in path.read_text().splitlines():
                try: rows.append(json.loads(line))
                except json.JSONDecodeError:
                    # An incomplete final write is retained in its raw file;
                    # only fully written and validated runs count as completed.
                    if line!=path.read_text().splitlines()[-1]: raise
        return rows
    rows=saved_rows()
    known={(r['planner'],r['seed']) for r in rows}
    if len(known)!=len(rows): raise RuntimeError('Duplicate completed native evaluation runs')
    if not rows and not (directory/'native.log').exists():
        tasks=[(list(algorithms),list(seeds),directory,req)]
    else:
        tasks=[]
        for key in algorithms:
            missing=[s for s in seeds if (NAMES[key],s) not in known]
            if missing:
                recovery=directory/'recovery'; recovery.mkdir(exist_ok=True)
                attempt=recovery/('attempt_%03d'%len(list(recovery.iterdir())))
                attempt.mkdir()
                resumed=request(cfg,frozen,missing,table,attempt/'native',(key,),fixed)
                resumed['experiment']['seed']=req['experiment']['seed']
                write(attempt/'request.json',resumed)
                tasks.append(([key],missing,attempt,resumed))
    for keys,missing,attempt,attempt_req in tasks:
        print('Native evaluation: %s, %d seeds; %s'%('/'.join(keys),len(missing),attempt/'native.log'),flush=True)
        with (attempt/'native.log').open('x') as log:
            process=subprocess.Popen([str(BUILD/'paper_benchmark'),'-c',str(attempt/'request.json')],cwd=ROOT,
                env=environment(),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                code=process.wait(timeout=max(120,len(missing)*len(keys)*5))
            except BaseException:
                import os, signal
                os.killpg(process.pid,signal.SIGTERM)
                try: process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL); process.wait()
                raise
        write(attempt/'execution.json',{'returncode':code})
        if code: raise RuntimeError('Native evaluation failed; inspect '+str(attempt/'native.log'))
    rows=saved_rows()
    if len({(r['planner'],r['seed']) for r in rows})!=len(rows):
        raise RuntimeError('Duplicate completed native evaluation runs')
    return summarize(cfg,seeds,table,rows,directory,agents,algorithms)


def summarize(cfg,seeds,table,rows,directory,agents=None,algorithms=('FLIT',)):
    output={}
    all_observations=[]; Krows=[]
    for key in algorithms:
        selected=sorted((r for r in rows if r['planner']==NAMES[key]),key=lambda r:list(seeds).index(r['seed']))
        if len(selected)!=len(seeds) or [r['seed'] for r in selected]!=list(seeds):
            raise RuntimeError('Native evaluation seed panel is incomplete or reordered')
        runs=[]
        for row in selected:
            run=budgeted_run(row['raw'],cfg['scene']['maxTime'])
            events=[{'time':t,'cost':c,'seq':i} for i,(t,c) in enumerate(run['events'])]
            run['J']=objective.score(events,cfg); run['seed']=row['seed']
            runs.append(run)
            for kind,obs,stats in row.get('observations',[]):
                all_observations.append(obs)
                if kind=='K': Krows.append((obs,stats))
        output[key]={'runs':runs,'successes':sum(r['first_solution_seconds'] is not None for r in runs),
            'mean_J':float(np.mean([r['J'] for r in runs])),
            'initial_cost_median':_finite(pdt_median([r['initial_cost'] or math.inf for r in runs])),
            'final_cost_median':_finite(pdt_median([r['final_cost'] or math.inf for r in runs]))}
    if agents is not None and 'FLIT' in algorithms:
        validation=tables.validate(table,agents,cfg,all_observations)
        # Use actual q and available point count, rather than the uniform q=200 diagnostic.
        different=0
        for start in range(0,len(Krows),20000):
            part=Krows[start:start+20000]
            if not part: continue
            obs=np.asarray([r[0] for r in part]); stats=np.asarray([r[1] for r in part])
            native=np.asarray(run_json(
                [BUILD/'paper_training_worker','--lookup',table],obs.tolist()))[:,1]
            import torch
            with torch.no_grad(): direct=agents['K'].actor(torch.from_numpy(agents['K'].state(obs))).numpy().reshape(-1)
            scale=cfg['planner']['rgg_eta']*np.e*(1+1/cfg['scene']['dimensions'])*np.log(np.maximum(2,stats[:,0]))
            different+=int(np.sum(np.minimum(np.ceil(scale*native),stats[:,4]) != np.minimum(np.ceil(scale*direct),stats[:,4])))
        validation['K_request_different_rate_actual_q']=different/len(Krows) if Krows else None
        output['table_validation_on_all_development_observations']=validation
    write(directory/'results.json',output)
    return output


def _finite(value):
    return None if not math.isfinite(value) else value


def speed(flit, baseline, cfg):
    return quantile_speed_review([r['first_solution_seconds'] for r in flit['runs']],
                                 [r['first_solution_seconds'] for r in baseline['runs']],cfg)


def dominates(left,right,H):
    times=sorted({0,H,*(t for group in (left,right) for r in group['runs'] for t,_ in r['events'])})
    costs=[]
    for group in (left,right):
        array=np.full((len(group['runs']),len(times)),math.inf)
        for i,run in enumerate(group['runs']):
            for t,c in run['events']:
                array[i,np.searchsorted(times,t):]=c
        costs.append((np.isfinite(array).mean(axis=0),np.sort(array,axis=0)[len(array)//2]))
    (ls,lc),(rs,rc)=costs
    return bool(np.all(ls>=rs) and np.all(lc<=rc) and (np.any(ls>rs) or np.any(lc<rc)))


def select(candidates, baselines, cfg):
    if not candidates: raise RuntimeError('No eligible trained checkpoint')
    remaining=[c for c in candidates if not any(o is not c and dominates(o['metrics'],c['metrics'],cfg['scene']['maxTime']) for o in candidates)]
    def ranking(c):
        results=[speed(c['metrics'],baselines[k],cfg) for k in ('FIT','EIT')]
        complete=all(r['mean_time_reduction'] is not None for r in results)
        met=all(r['status']=='point_estimate_target_met' for r in results)
        return (c['metrics']['successes'],met,complete,
                min(r['mean_time_reduction'] for r in results) if complete else -math.inf,
                c['metrics']['mean_J'],-(c['metrics']['initial_cost_median'] or math.inf),
                -(c['metrics']['final_cost_median'] or math.inf),-c['episode'])
    chosen=max(remaining,key=ranking)
    return {'episode':chosen['episode'],'table':chosen['table'],'checkpoint':chosen['checkpoint'],
            'development_successes':chosen['metrics']['successes'],
            'speed_vs_FIT':speed(chosen['metrics'],baselines['FIT'],cfg),
            'speed_vs_EIT':speed(chosen['metrics'],baselines['EIT'],cfg),
            'pareto_remaining_episodes':[c['episode'] for c in remaining],
            'comparison_status':'development_selection_only_not_final_visual_acceptance'}
