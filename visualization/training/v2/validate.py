"""Validate the locked v2 checkpoint; holdout runs never reselect the model."""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch

BASE = Path(__file__).resolve().parents[1]
ROOT = next(parent for parent in BASE.parents
            if (parent/'ompl/pdt').is_dir() and (parent/'ddpg_training').is_dir())
sys.path[:0] = [str(BASE.parent), str(ROOT)]
from training.v2.train import Agent, summary, write, sha
from training.src.rules import evaluate_numpy, RULES


def native(run, cfg, model, seeds, destination, context_config=None):
    destination.mkdir(parents=True, exist_ok=True)
    identity = dict(model_sha256=sha(model), config_sha256=sha(run/'config.json'), seeds=seeds)
    if cfg.get('profile')=='performance-v3':
        identity.update(evaluation_horizon=cfg['scene']['maxTime'],runtime_planner=cfg['planner'])
    if context_config is not None:
        identity['evaluation_context_sha256']=sha(context_config)
    lock = destination/'evaluation_identity.json'
    if lock.exists() and json.loads(lock.read_text()) != identity:
        raise RuntimeError('Cached native evaluation belongs to another model/configuration')
    write(lock, identity)
    rows = []
    for seed in seeds:
        path = destination/('%s.json' % seed)
        if path.exists():
            result = json.loads(path.read_text())
        else:
            request = dict(scene=cfg['scene'], planner=cfg['planner'], mode='native', seed=seed,
                           trace=True, native_context_config=str(context_config or run/'native_context.json'),
                           table=str(model), action_bounds={'K': [1, 6]})
            proc = subprocess.run([str(BASE/'build/pa2_worker')],
                input=json.dumps(request)+'\n', capture_output=True, text=True, check=True)
            (destination/('%s.log' % seed)).write_text(proc.stderr)
            result = json.loads(proc.stdout)
            if result['event'] != 'done' or not result['valid']:
                raise RuntimeError(result)
            write(path, result)
        rows.append(summary(result, cfg))
        print('NATIVE', seed, 'B', rows[-1]['B'], 'same-q psi', rows[-1]['same_q_psi_p90_p10'], flush=True)
    report = dict(model=str(model), model_sha256=sha(model), runs=rows,
                  successes=sum(r['success'] for r in rows), total=len(rows),
                  all_paths_valid=all(r['valid'] for r in rows),
                  mean_quality=float(np.mean([r['quality'] for r in rows])),
                  median_B_calls=float(np.median([r['B_calls'] for r in rows])),
                  median_B_p90_p10=float(np.median([r['B']['p90_p10'] for r in rows])),
                  median_same_q_psi_p90_p10=float(np.median([r['same_q_psi_p90_p10'] for r in rows])))
    write(destination/'summary.json', report)
    return report


def numeric(run, cfg, episode, out):
    model = run/'exports'/('ep%06d.model' % episode)
    doc = json.loads(model.read_text())
    init = json.loads((run/'exports/ep000000.model').read_text())
    state = torch.load(run/'checkpoints'/('ep%06d.pt' % episode), weights_only=False)
    observations = []
    for path in sorted((run/'development'/('ep%06d' % episode)).glob('[0-9]*.json')):
        observations += [e['observation'] for e in json.loads(path.read_text())['trace']]
    uniform_count = 5000
    x = np.concatenate((np.random.default_rng(1702).uniform(0, 1, (uniform_count, 3)), observations))
    proc = subprocess.run([str(BASE/'build/pa2_worker'), '--lookup', str(model)],
                          input=json.dumps(x.tolist()), capture_output=True, text=True, check=True)
    actual = np.array(json.loads(proc.stdout)); report = {}
    for j, kind in enumerate(['B', 'K']):
        expected, weights = evaluate_numpy(doc['controllers'][kind], x, True)
        error = float(np.max(np.abs(actual[:, j]-expected)))
        assert error < 1e-10 and np.max(np.abs(weights.sum(-1)-1)) < 1e-12
        agent = Agent(kind, cfg, cfg['seed']+j)
        agent.actor.load_state_dict(state['agents'][kind]['actor'])
        with torch.no_grad():
            values = agent.actor(torch.tensor(x, dtype=torch.float32)).numpy().ravel()
        float_error = float(np.max(np.abs(values-actual[:, j])))
        actual_float_error = float(np.max(np.abs(values[uniform_count:]-actual[uniform_count:, j])))
        assert actual_float_error < (.001 if kind == 'B' else .0001)
        changes = {key: float(np.max(np.abs(np.array(doc['controllers'][kind][key])-
                                           np.array(init['controllers'][kind][key]))))
                   for key in ['centers', 'sigmas', 'consequents']}
        assert all(value > 0 for value in changes.values())
        branch=doc['controllers'][kind]
        for parameter_values in (branch['centers'],branch['sigmas'],branch['consequents']):
            assert np.isfinite(parameter_values).all()
        assert np.min(branch['sigmas'])>=.005 and np.max(branch['sigmas'])<=.45
        assert np.min(branch['consequents'])>=branch['bounds'][0] and np.max(branch['consequents'])<=branch['bounds'][1]
        assert state['agents'][kind]['actor_updates']>0
        centers = np.array(branch['centers'])
        assert np.all(np.diff(centers, axis=-1) > 0)
        with (out/(kind+'_rules.csv')).open('w') as stream:
            writer = csv.writer(stream)
            writer.writerow(['rule', 'global_set', 'local_set', 'measure_set', 'initial_consequent', 'trained_consequent'])
            for r, (g, l, m) in enumerate(RULES):
                writer.writerow([r, g, l, m, init['controllers'][kind]['consequents'][r],
                                 doc['controllers'][kind]['consequents'][r]])
        report[kind] = dict(Cpp_numpy_error=error, checkpoint_float32_error=float_error,
                            checkpoint_float32_actual_domain_error=actual_float_error,
                            checkpoint_float32_uniform_domain_error=float(np.max(
                                np.abs(values[:uniform_count]-actual[:uniform_count, j]))),
                            canonical_rollout_and_deployment_arithmetic='float64_TSK',
                            checkpoint_float32_B_rounding_disagreements=int(np.sum(
                                np.floor(values+.5)!=np.floor(actual[:, j]+.5))) if kind == 'B' else None,
                            parameter_changes_max_abs=changes, actor_updates=state['agents'][kind]['actor_updates'])
    report.update(inputs=len(x), model_sha256=sha(model), rule_reconstruction=True)
    write(out/'numerical_validation.json', report)


def plots(run, cfg, episode, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    records = [json.loads(p.read_text())['summary'] for p in sorted((run/'episodes').glob('ep*.json'))]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    series = [('J', 'Task return'), ('B_calls', 'Actual B decisions'), ('B', 'B action P90 - P10')]
    for ax, (key, label) in zip(axes, series):
        values = np.array([r[key]['p90_p10'] if key == 'B' else r[key] for r in records])
        ax.plot(np.arange(1, len(values)+1), values, alpha=.25, lw=.7)
        if len(values) >= 24:
            ax.plot(np.arange(24, len(values)+1), np.convolve(values, np.ones(24)/24, mode='valid'))
        ax.axvline(episode, color='black', ls='--', lw=.8); ax.set_ylabel(label); ax.grid(alpha=.2)
    axes[-1].set_xlabel('Training episode (exploration enabled; use evaluation for demo amplitude)')
    fig.tight_layout(); fig.savefig(out/'training.png', dpi=150); plt.close(fig)
    document = json.loads((run/'exports'/('ep%06d.model' % episode)).read_text())
    initial = json.loads((run/'exports/ep000000.model').read_text())
    fig, axes = plt.subplots(2, 3, figsize=(12, 6)); x = np.linspace(0, 1, 1000)
    for row, kind in enumerate(['B', 'K']):
        for axis, label in enumerate(['Global invalid ratio', 'Branch-local invalid ratio', 'Informed measure']):
            ax = axes[row, axis]
            for model, style in [(initial, '--'), (document, '-')]:
                branch = model['controllers'][kind]
                for k, color in enumerate(['tab:blue', 'tab:orange', 'tab:red']):
                    mu = np.exp(-.5*((x-branch['centers'][axis][k])/branch['sigmas'][axis][k])**2)
                    ax.plot(x, mu, style, color=color, lw=1.3)
            ax.set_title(kind+' / '+label); ax.grid(alpha=.2)
    fig.suptitle('Calibrated membership functions: dashed initial, solid trained')
    fig.tight_layout(); fig.savefig(out/'memberships.png', dpi=150); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--run', default='pa2_rules_v2')
    parser.add_argument('--seed-start', type=int)
    args = parser.parse_args(); run = BASE/'runs'/args.run
    cfg = json.loads((run/'config.json').read_text())
    selection = json.loads((run/'selection.json').read_text()); episode = selection['selected']['episode']
    model = run/'exports'/('ep%06d.model' % episode)
    out = run/'validation'; out.mkdir(exist_ok=True)
    numeric(run, cfg, episode, out)
    seeds = list(range(args.seed_start, args.seed_start+24)) if args.seed_start is not None else cfg['experiment']['independent_seeds']
    report = native(run, cfg, model, seeds, out/('native_ep%06d_seed%d' % (episode, seeds[0])))
    write(out/'locked_evaluation.json', dict(episode=episode, independent_not_used_for_selection=True,
                                            report=report, no_external_algorithm_comparison=not cfg['experiment'].get('external_algorithm_comparisons',False)))
    native(run, cfg, model, [selection.get('demo_seed',cfg['experiment']['preferred_demo_seed'])], out/('preferred_demo_ep%06d' % episode))
    plots(run, cfg, episode, out)
    print('VALIDATION_OK', episode, report['successes'], '/', report['total'], flush=True)


if __name__ == '__main__':
    main()
