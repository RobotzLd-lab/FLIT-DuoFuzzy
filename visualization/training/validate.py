"""Frozen-policy validation and publication-oriented evidence, without re-selection."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

BASE = Path(__file__).resolve().parent
ROOT = next(parent for parent in BASE.parents
            if (parent/'ompl/pdt').is_dir() and (parent/'ddpg_training').is_dir())
sys.path[:0] = [str(BASE.parent), str(ROOT)]
from training.train import summary, write, sha
from training.src.rules import RuleActor, evaluate_numpy, RULES

RUN=BASE/'runs/pa2_rules_v1'
cfg=json.loads((RUN/'config.json').read_text())
selection=json.loads((RUN/'selection.json').read_text())
ep=selection['selected']['episode']
model=RUN/'exports'/('ep%06d.model'%ep)
document=json.loads(model.read_text())
untrained=json.loads((RUN/'exports/ep000000.model').read_text())
OUT=RUN/'validation';OUT.mkdir(exist_ok=True)


def numeric():
    observed=[]
    for path in sorted((RUN/'independent'/('ep%06d'%ep)).glob('[0-9]*.json')):
        observed += [r['observation'] for r in json.loads(path.read_text())['trace']]
    observed=np.array(observed)
    uniform=np.random.default_rng(441908).uniform(0,1,(20000,3))
    x=np.concatenate((uniform,observed))
    proc=subprocess.run([str(BASE/'build/pa2_worker'),'--lookup',str(model)],
        input=json.dumps(x.tolist()),capture_output=True,text=True,check=True)
    actual=np.asarray(json.loads(proc.stdout));report={}
    state=torch.load(RUN/'checkpoints'/('ep%06d.pt'%ep),weights_only=False)
    for j,k in enumerate(('B','K')):
        expected,weights=evaluate_numpy(document['controllers'][k],x,True)
        error=float(np.max(np.abs(expected-actual[:,j])))
        if error>1e-10:raise RuntimeError('Native rule reconstruction mismatch')
        actor=RuleActor(*document['controllers'][k]['bounds'])
        actor.load_state_dict(state['agents'][k]['actor'])
        with torch.no_grad():training_values=actor(torch.tensor(x,dtype=torch.float32)).numpy().ravel()
        training_error=float(np.max(np.abs(training_values-actual[:,j])))
        if training_error>(.001 if k=='B' else .00001):raise RuntimeError('Checkpoint/export mismatch')
        if np.max(np.abs(weights.sum(-1)-1))>1e-12:raise RuntimeError('Invalid fuzzy weights')
        old=untrained['controllers'][k];new=document['controllers'][k]
        delta={name:float(np.max(np.abs(np.array(new[name])-np.array(old[name]))))
            for name in ('centers','sigmas','consequents')}
        if any(d<=0 for d in delta.values()):raise RuntimeError('A claimed learned parameter group never changed')
        report[k]=dict(max_abs_Cpp_numpy_error=error,parameter_changes_max_abs=delta,
            checkpoint_float32_vs_Cpp_float64_max_abs_error=training_error,
            integer_B_disagreements=int(np.sum(np.floor(training_values+.5)!=np.floor(actual[:,j]+.5))) if k=='B' else None,
            observed_continuous_range=[float(expected[len(uniform):].min()),float(expected[len(uniform):].max())])
        with (OUT/(k+'_rules.csv')).open('w') as f:
            writer=csv.writer(f);writer.writerow(['rule','global_set','local_set','measure_set','initial_consequent','trained_consequent'])
            for r,(g,l,m) in enumerate(RULES):writer.writerow([r,g,l,m,old['consequents'][r],new['consequents'][r]])
    report.update(uniform_inputs=len(uniform),actual_observations=len(observed),
        model_sha256=sha(model),all_rule_weights_reconstruct_actual_action=True)
    write(OUT/'numerical_validation.json',report)
    return report


def native_panel(path,seeds,label):
    directory=OUT/label;directory.mkdir(exist_ok=True)
    rows=[]
    for seed in seeds:
        dst=directory/(str(seed)+'.json')
        if dst.exists():result=json.loads(dst.read_text())
        else:
            request=dict(scene=cfg['scene'],planner=cfg['planner'],mode='native',seed=seed,
                trace=True,native_context_config=str(RUN/'native_context.json'),table=str(path),
                action_bounds={'K':[1,6]})
            proc=subprocess.run([str(BASE/'build/pa2_worker')],input=json.dumps(request)+'\n',
                capture_output=True,text=True,check=True,cwd=ROOT)
            (directory/(str(seed)+'.log')).write_text(proc.stderr)
            result=json.loads(proc.stdout)
            if result['event']!='done':raise RuntimeError(result)
            write(dst,result)
        rows.append(summary(result,cfg))
    report=dict(model=str(path),runs=rows,successes=sum(r['success'] for r in rows),
        total=len(rows),mean_quality_including_failures=float(np.mean([r['quality'] for r in rows])),
        mean_J=float(np.mean([r['J'] for r in rows])),
        B_calls_median=float(np.median([r['B_calls'] for r in rows])),
        K_calls_median=float(np.median([r['K_calls'] for r in rows])))
    write(directory/'summary.json',report)
    print(label,report['successes'],'/',len(rows),flush=True)
    return report


def plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    episodes=[json.loads(p.read_text()) for p in sorted((RUN/'episodes').glob('ep*.json'))]
    fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
    for ax,key,title in zip(axes,('J','B_calls','K_calls'),('Trajectory reward','Actual B decisions','Actual K decisions')):
        values=np.array([d['summary'][key] for d in episodes])
        ax.plot(np.arange(1,len(values)+1),values,alpha=.25,lw=.7)
        rolling=np.convolve(values,np.ones(24)/24,mode='valid')
        ax.plot(np.arange(24,len(values)+1),rolling,lw=1.8)
        ax.set_ylabel(title);ax.axvline(ep,color='black',ls='--',lw=.8);ax.grid(alpha=.2)
    axes[-1].set_xlabel('Training episode');fig.tight_layout();fig.savefig(OUT/'training.png',dpi=160);plt.close(fig)
    x=np.linspace(0,1,401)
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for row,k in enumerate(('B','K')):
        for axis,name in enumerate(('Global invalid ratio','Local invalid ratio','Informed measure')):
            ax=axes[row,axis]
            for idx,color in enumerate(('tab:blue','tab:orange','tab:red')):
                for model_,style in ((untrained['controllers'][k],'--'),(document['controllers'][k],'-')):
                    mu=np.exp(-.5*((x-model_['centers'][axis][idx])/model_['sigmas'][axis][idx])**2)
                    ax.plot(x,mu,style,color=color,lw=1.4,alpha=.8)
            ax.set_title(k+' / '+name);ax.set_ylim(0,1.05);ax.grid(alpha=.2)
    fig.suptitle('Dashed: initialization; solid: trained membership functions')
    fig.tight_layout();fig.savefig(OUT/'memberships.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    check=numeric()
    candidates=[]
    for c in selection['candidates']:
        if not c['episode']:continue
        state=torch.load(RUN/'checkpoints'/('ep%06d.pt'%c['episode']),weights_only=False)
        counts={k:state['agents'][k]['actor_updates'] for k in ('B','K')}
        candidates.append(dict(episode=c['episode'],actor_updates=counts,eligible=all(n>0 for n in counts.values())))
    allowed={c['episode'] for c in candidates if c['eligible']}
    eligible=[c for c in selection['candidates'] if c['episode'] in allowed]
    winner=max(eligible,key=lambda c:(c['successes'],c['mean_quality'],c['mean_J'],-c['episode']))
    if winner['episode']!=ep:raise RuntimeError('Selected checkpoint violates pre-registered eligibility')
    write(OUT/'selection_eligibility.json',dict(candidates=candidates,selected_episode=ep,passed=True))
    baseline=native_panel(RUN/'exports/ep000000.model',cfg['experiment']['independent_seeds'],'native_ep0')
    learned=native_panel(model,cfg['experiment']['independent_seeds'],'native_selected')
    write(OUT/'native_comparison.json',dict(locked_selected_episode=ep,untrained=baseline,trained=learned,
        evaluation_only_not_used_for_selection=True,external_algorithm_comparisons=False,
        limitations=['Fixed PA2 geometry only','No architecture-ablation claim','Wall-clock results depend on system load']))
    plots()
