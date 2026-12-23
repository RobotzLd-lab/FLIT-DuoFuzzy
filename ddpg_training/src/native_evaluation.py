"""Development measurements through the real PDT benchmark and its raw CSV.

The public global RNG workflow is preserved: no private ddpgSeeds, per-planner
seed overrides, missing-run splicing, or changes to comparator configuration.
"""
import copy
import csv
import math
from pathlib import Path
import subprocess
import numpy as np

from . import objective
from .benchmark_metrics import budgeted_run, pdt_median, quantile_speed_review
from .common import ROOT, environment, read, sha, write

NATIVE = ROOT/'ompl/pdt/build-fuzzy/bin/benchmark'
NAMES = {'EIT':'defaultEITstar', 'FIT':'defaultFITstar', 'FLIT':'default_FLITSTAR'}


def merge_patch(target, patch):
    if not isinstance(patch, dict):
        return copy.deepcopy(patch)
    result = copy.deepcopy(target) if isinstance(target, dict) else {}
    for key, value in patch.items():
        if value is None:
            result.pop(key, None)
        else:
            result[key] = merge_patch(result.get(key), value)
    return result


def resolve_context_files(source, directory):
    """Mirror PDT contextFile expansion, freezing geometry before experiment I/O."""
    resolved = copy.deepcopy(source)
    for name, scene in resolved.get('context', {}).items():
        if not isinstance(scene, dict) or 'contextFile' not in scene:
            continue
        reference = scene['contextFile']
        if not isinstance(reference, str) or not reference:
            raise ValueError('contextFile must be a nonempty string')
        path = Path(reference)
        if not path.is_absolute():
            path = Path(directory)/path
        external = read(path)
        contexts = external.get('context') if isinstance(external, dict) else None
        target = contexts.get(name) if isinstance(contexts, dict) else None
        if not isinstance(target, dict):
            raise ValueError('contextFile must contain context.'+name+' as an object: '+str(path))
        if 'contextFile' in target:
            raise ValueError('Nested contextFile references are not supported: '+str(path))
        resolved['context'][name] = merge_patch(target, {k:v for k,v in scene.items() if k != 'contextFile'})
    return resolved


def resolve_defaults(source, source_directory=None):
    defaults = {}
    root = ROOT/'ompl/pdt/parameters/defaults'
    for folder, flag in [('contexts','Context'), ('planners','Planner'),
                         ('objectives','Objective'), ('reports','Report')]:
        if source.get('experiment', {}).get('loadDefault'+flag+'Config', True):
            for path in sorted((root/folder).glob('*.json')):
                patch = read(path)
                if folder == 'contexts':
                    patch = resolve_context_files(patch, path.parent)
                defaults = merge_patch(defaults, patch)
    return merge_patch(defaults, resolve_context_files(source, source_directory or Path.cwd()))


def parse_csv(path, cfg, runs, algorithms):
    rows = list(csv.reader(Path(path).open()))
    if len(rows) != 2*runs*len(algorithms):
        raise RuntimeError('Incomplete native CSV; partial experiments cannot be resumed by splicing runs')
    groups = {NAMES[k]: [] for k in algorithms}
    for time_row, cost_row in zip(rows[::2], rows[1::2]):
        name = time_row[0].strip()
        if name not in groups or cost_row[0].strip() != name or len(time_row) != len(cost_row):
            raise RuntimeError('Invalid native CSV pair')
        times, costs = [[float(v) for v in row[1:] if v.strip()] for row in (time_row, cost_row)]
        if len(times) != len(costs):
            raise RuntimeError('Mismatched native observations')
        run = budgeted_run(zip(times, costs), cfg['scene']['maxTime'])
        events = [dict(time=t, cost=c, seq=i) for i, (t, c) in enumerate(run['events'])]
        run['J'] = objective.score(events, cfg)
        run['run_index'] = len(groups[name])
        groups[name].append(run)
    output = {}
    for key in algorithms:
        selected = groups[NAMES[key]]
        if len(selected) != runs:
            raise RuntimeError('Native planner run count differs from specification')
        output[key] = {'runs': selected,
            'successes': sum(r['first_solution_seconds'] is not None for r in selected),
            'mean_J': float(np.mean([r['J'] for r in selected])),
            'initial_cost_median': finite(pdt_median([r['initial_cost'] or math.inf for r in selected])),
            'final_cost_median': finite(pdt_median([r['final_cost'] or math.inf for r in selected]))}
    if 'FLIT' in output:
        output['comparison'] = {key: quantile_speed_review(
            [r['first_solution_seconds'] for r in output['FLIT']['runs']],
            [r['first_solution_seconds'] for r in output[key]['runs']], cfg)
            for key in ('FIT', 'EIT') if key in output}
    return output


def finite(value):
    return value if math.isfinite(value) else None


def evaluate(cfg, frozen, table, directory, root_seed, runs=128,
             algorithms=('EIT','FIT','FLIT'), report=False):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    request = copy.deepcopy(frozen['source'])
    request['planner'] = copy.deepcopy(frozen['planners'])
    request['planner'][NAMES['FLIT']]['tensorFile'] = str(Path(table).resolve())
    request['experiment'].update(planners=[NAMES[k] for k in algorithms], seed=int(root_seed),
        numRuns=runs, baseDirectory=str(directory/'native'), skipReport=not report, validatePaths=True,
        loadDefaultPlannerConfig=False, loadDefaultContextConfig=False,
        loadDefaultObjectiveConfig=False, loadDefaultReportConfig=False)
    for key in ('ddpgSeeds','ddpgRuntime','ddpgFixed'):
        request['experiment'].pop(key, None)
    for key in ('Context','Planner','Objective','Report'):
        request['experiment']['loadDefault'+key+'Config'] = False
    request.setdefault('log', {})['level'] = 'warn'
    identity = {'binary':str(NATIVE), 'binary_sha256':sha(NATIVE), 'table_sha256':sha(table),
                'metadata_sha256':sha(str(table)+'.json'), 'root_seed':int(root_seed),
                'runs_per_planner':runs, 'algorithms':list(algorithms)}
    if (directory/'request.json').exists():
        if read(directory/'request.json') != request or read(directory/'identity.json') != identity:
            raise RuntimeError('Development evaluation identity changed')
        if (directory/'results.json').exists():
            return read(directory/'results.json')
        raise RuntimeError('Interrupted native experiment retained; rerun as a new complete attempt')
    write(directory/'request.json', request)
    write(directory/'identity.json', identity)
    print('Real PDT development evaluation: %d runs, root=%d, %s' % (runs, root_seed, directory), flush=True)
    with (directory/'native.log').open('x') as log:
        process = subprocess.Popen([str(NATIVE), '-c', str(directory/'request.json')],
            cwd=ROOT/'ompl/pdt/build-fuzzy', env=environment(), stdout=log, stderr=subprocess.STDOUT)
        try:
            # High-dimensional training may use budgets longer than five seconds.
            # Allow setup, full-grid path validation, and an in-flight native
            # operation to finish; only observations within H enter metrics.
            code = process.wait(timeout=max(300, runs*len(algorithms)*(4*cfg['scene']['maxTime']+5)))
        except BaseException:
            process.terminate()
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired: process.kill(); process.wait()
            raise
    write(directory/'execution.json', {'returncode':code})
    if code:
        raise RuntimeError('Native development evaluation failed: '+str(directory/'native.log'))
    files = list((directory/'native').glob('*/raw/results_0.csv'))
    if len(files) != 1:
        raise RuntimeError('Expected exactly one complete native experiment')
    output = parse_csv(files[0], cfg, runs, algorithms)
    output['identity'] = identity
    output['raw_csv'] = str(files[0])
    write(directory/'results.json', output)
    print('Development result:', {k:{'successes':v['successes'], 'J':v['mean_J'],
        'initial':v['initial_cost_median'], 'final':v['final_cost_median']}
        for k,v in output.items() if k in algorithms}, output.get('comparison'), flush=True)
    return output
