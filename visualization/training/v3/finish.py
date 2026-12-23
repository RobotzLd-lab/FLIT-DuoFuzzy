"""Lock a trained candidate, test untouched seeds, preserve all baseline models."""
import argparse,copy,json,os,random,shutil,subprocess,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=next(p for p in BASE.parents if (p/'ompl/pdt').is_dir())
p=argparse.ArgumentParser();p.add_argument('--run',default='pb2_rules_v3_costfirst');p.add_argument('--validate-only',action='store_true');a=p.parse_args()
os.environ['PB2_RUN']=a.run;sys.path[:0]=[str(BASE.parent),str(ROOT)]
from training.v3.compare import RUN,NAME,read,write,evaluate,sha,constant_model
from training.v2.validate import native,numeric,plots
from training.v2.deploy import pipeline,deploy
from training.v2.write_report import analyze
cfg=read(RUN/'config.json');selection=read(RUN/'selection.json');ep=selection['selected']['episode'];seed=selection['demo_seed'];model=RUN/'exports'/f'ep{ep:06d}.model'
out=RUN/'validation';out.mkdir(exist_ok=True)
identity={'episode':ep,'demo_seed':seed,'model_sha256':sha(model),'config_sha256':sha(RUN/'config.json'),
 'runtime_overrides_sha256':sha(RUN/'deployment_options.json') if (RUN/'deployment_options.json').exists() else None,
 'comparison_binary_sha256':sha(ROOT/'ompl/pdt/build-fuzzy/bin/learned_flit_comparison'),
 'worker_binary_sha256':sha(BASE/'build/pa2_worker'),
 'baseline_planner_configs_sha256':sha(RUN/'baseline_planner_configs.json'),
 'source_context_sha256':sha(BASE/'runs/pb2_rules_v2/deployment_context.json'),
 'seeds':cfg['experiment']['independent_seeds']}
lock=out/'final_selection_lock.json'
if lock.exists() and read(lock)!=identity:raise RuntimeError('Independent panel is locked to a different selection')
write(lock,identity)
numeric(RUN,cfg,ep,out)
training_planner=copy.deepcopy(cfg['planner'])
runtime_overrides=read(RUN/'deployment_options.json') if (RUN/'deployment_options.json').exists() else {}
cfg['planner'].update(runtime_overrides)
report=native(RUN,cfg,model,cfg['experiment']['independent_seeds'],out/'independent_native')
write(out/'locked_evaluation.json',{'episode':ep,'independent_not_used_for_selection':True,'report':report,'no_external_algorithm_comparison':False})
# Compare the original amplitude targets over their original 3-second horizon.
# The shorter training horizon is reported separately, not treated as equivalent.
long_cfg=copy.deepcopy(cfg);long_cfg['scene']['maxTime']=3.
long_context=read(RUN/'native_context.json')
long_context['context'][cfg['scene']['name']]['maxTime']=3.
long_path=out/'visual_development_context_3s.json';write(long_path,long_context)
long_visual=native(RUN,long_cfg,model,cfg['experiment']['development_seeds'],
                   out/'visual_development_3s',context_config=long_path)
# Full 3-second native trajectories show both early behavior and later real drops.
comparisons=[]
planners=[NAME,'defaultEITstar','defaultFITstar','defaultRRTConnect']
order_rng=random.Random(cfg['seed']+77)
for seed_index,test_seed in enumerate(cfg['experiment']['independent_seeds']):
 order=list(planners);order_rng.shuffle(order)
 for planner in order:
  evaluate(planner,planner,model if planner==NAME else None,
    seeds=[test_seed],horizon=3.,panel='independent_comparison')
 print('INDEPENDENT_ROUND',seed_index+1,'/',len(cfg['experiment']['independent_seeds']),flush=True)
for planner in planners:
 comparisons.append(evaluate(planner,planner,model if planner==NAME else None,
    seeds=cfg['experiment']['independent_seeds'],horizon=3.,panel='independent_comparison'))
old=evaluate('previous_PB2_V2',model=BASE/'runs/pb2_rules_v2/exports/ep000320.model',
 seeds=cfg['experiment']['independent_seeds'],horizon=.4,panel='independent_comparison')
fixed=evaluate('constant_reference',model=constant_model(100,1.05),options=cfg['planner'],
 seeds=cfg['experiment']['independent_seeds'],horizon=.4,panel='independent_comparison')
write(out/'four_algorithm_comparison.json',{'seeds':cfg['experiment']['independent_seeds'],'horizon':3.,'algorithms':comparisons,'previous_model':old,'constant_action_ablation':fixed,
 'timing':'native continuous solve, construction/setup included, model loading and path validation outside timing; no GUI rendering',
 'RRTConnect':'ordinary nonanytime planner; no artificial restart/smoothing wrapper'})
source=Path(selection['real_visualization_selection']['snapshot']);shutil.copy2(source,out/'demo_snapshots.json')
visual=analyze(out/'demo_snapshots.json',model)
pipe=pipeline(RUN,ep,seed,out,2400)
result=subprocess.run([str(ROOT/'ompl/pdt/build-fuzzy/bin/visualization_compatibility_check'),'-c',str(pipe)],capture_output=True,text=True,cwd=ROOT/'ompl/pdt/build-fuzzy',timeout=180)
(out/'compatibility.log').write_text(result.stdout+result.stderr)
if result.returncode:raise RuntimeError(result.stderr+result.stdout)
plots(RUN,cfg,ep,out)
result=subprocess.run([sys.executable,str(BASE/'v2/plot_demo.py'),str(out/'demo_snapshots.json'),'--scene','PB2','--output',str(out/'demo_controls.png')],capture_output=True,text=True)
(out/'plot.log').write_text(result.stdout+result.stderr)
if result.returncode:raise RuntimeError(result.stderr)
protected=read(RUN/'before.json');changed=[]
for path,digest in protected.items():
 if '/runs/' in path and sha(path)!=digest:changed.append(path)
if changed:raise RuntimeError('Prior accepted artifacts changed: '+str(changed))
new=comparisons[0];others=comparisons[1:]
advantage={'first_solution_time':all(new['median_first_time']<r['median_first_time'] for r in others),
 'first_solution_cost':all(r['median_first_cost'] is None or new['median_first_cost']<r['median_first_cost'] for r in others),
 'final_path_cost':all(r['median_final_cost'] is None or new['median_final_cost']<=r['median_final_cost'] for r in others),
 'early_quality_utility':all(new['mean_early_utility']>r['mean_early_utility'] for r in others),
 'target_5pct_time':all(new['targets']['0.05']['censored_median']<r['targets']['0.05']['censored_median'] for r in others),
 'target_2pct_time':all(new['targets']['0.02']['censored_median']<r['targets']['0.02']['censored_median'] for r in others),
 'successes':all(new['successes']>=r['successes'] for r in others)}
targets=cfg['experiment']['demo_targets']
visual_targets={
 'fixed_demo_B_calls_and_span':visual['demo_targets_met'],
 'development_3s_median_B_calls':long_visual['median_B_calls']>=targets['median_B_calls'],
 'development_3s_median_B_p90_p10':long_visual['median_B_p90_p10']>=targets['median_B_p90_p10'],
 'development_3s_median_same_q_psi_p90_p10':long_visual['median_same_q_psi_p90_p10']>=targets['median_same_q_psi_p90_p10']}
summary=dict(selected_episode=ep,demo_seed=seed,model_sha256=sha(model),real_visualization_pipeline_passed=visual['structural_visual_checks'],
 training_planner=training_planner,runtime_overrides=runtime_overrides,runtime_planner=cfg['planner'],
 numerical_validation=read(out/'numerical_validation.json'),visual=visual,independent_successes=report['successes'],independent_total=report['total'],
 performance_advantages=advantage,full_advantage_verified=all(advantage.values()),
 visual_target_checks=visual_targets,
 visual_development_3s=long_visual,
 all_requested_targets_verified=all(advantage.values()) and all(visual_targets.values()),
 prior_model_artifacts_preserved=True,user_visual_acceptance='pending',live_GUI_inspected=False,
 status='trained_validated_candidate_pending_user_review',requirements_not_assumed_passed=True)
write(out/'final_summary.json',summary)
write(RUN/'delivery_complete.json',summary)
complete=read(RUN/'training_complete.json')
complete.update(selected_episode=ep,status=summary['status'],independent_successes=report['successes'],
                independent_total=report['total'],full_advantage_verified=summary['full_advantage_verified'])
write(RUN/'training_complete.json',complete)
print('V3_FINAL_VALIDATION',json.dumps({k:summary[k] for k in ['selected_episode','independent_successes','independent_total','performance_advantages','full_advantage_verified']}),flush=True)
if not a.validate_only:
 if report['successes']<.96*report['total']:raise RuntimeError('Short-horizon independent success gate failed; candidate not deployed')
 deploy(RUN)
