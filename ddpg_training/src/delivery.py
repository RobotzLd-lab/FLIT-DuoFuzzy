"""Use the existing daily benchmark entry and retain every complete report."""
import copy
import datetime
from pathlib import Path

from . import tables
from .common import ROOT, read, write


def locked(run):
    run=Path(run).resolve()
    complete=read(run/'complete.json')
    selected=read(run/'selected.json'); cfg=read(run/'config.json')
    if cfg['version']=='pa8_fuzzy_ddpg_v3_5':
        raise RuntimeError('Historical private-runtime export: revalidate it as a new native candidate before deployment')
    if complete['selected']['table']!=selected['table']:
        raise RuntimeError('Completed selection differs from selected.json')
    tables.validate_identity(selected['table'],cfg)
    return run,selected,cfg


def deploy(run):
    run,selected,cfg=locked(run)
    path=ROOT/'ompl/pdt/parameters/defaults/planners/default_FLITSTAR.json'
    value=read(path); old=copy.deepcopy(value)
    flit=value['planner']['default_FLITSTAR']; frozen=read(run/'benchmark_snapshot.json')['planners']['default_FLITSTAR']
    flit.clear(); flit.update(copy.deepcopy(frozen)); flit['tensorFile']=selected['table']
    flit['type']='LearnedFLITstar'
    flit['modelInterface']=read(selected['table']+'.json').get('inference_contract','fuzzy_ddpg_v1')
    flit['ddpgModelVersion']=cfg['version']
    if value==old:
        print('Daily benchmark already selects:',selected['table']); return
    folder=run/'deployment'; folder.mkdir(exist_ok=True)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    write(folder/(stamp+'_before.json'),old)
    write(folder/(stamp+'_after.json'),value)
    write(path,value,replace=True)
    print('Daily FLIT configuration now selects the locked DDPG table:',selected['table'])
    print('Original command: cd ompl/pdt/build-fuzzy && ./bin/benchmark -c ../parameters/demo/benchmark_demo.json')


def report(run):
    run,selected,cfg=locked(run)
    folder=run/'reports'; folder.mkdir(exist_ok=True)
    previous=sorted(folder.glob('report_*'))
    budget=cfg['benchmark_target']['report_acceptance']['default_max_random_reports']
    if len(previous)>=budget: raise RuntimeError('Finite random report budget exhausted; all reports have been retained')
    number=len(previous)+1
    destination=folder/('report_%02d'%number)
    seeds=read(run/'seeds.json')['display'][number-1]
    from . import native_evaluation
    from .common import timing_lock
    with timing_lock():
        result=native_evaluation.evaluate(cfg,read(run/'benchmark_snapshot.json'),selected['table'],
            destination,int(seeds[0]),100,report=True)
    summary=copy.deepcopy(result['comparison'])
    summary['visual_acceptance']='pending_user_judgment'
    write(destination/'target_check.json',summary)
    print('Eight-point speed checks:',destination/'target_check.json')
    print('Inspect the complete plot before deciding whether another random report is needed.')
