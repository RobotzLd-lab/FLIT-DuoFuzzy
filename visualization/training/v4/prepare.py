"""Freeze the first-solution pilot; unchanged observations, rules and action bounds."""
import copy, hashlib, json, math, sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
sys.path[:0]=[str(BASE.parent),str(ROOT)]
from training.v2.train import write, sha
from training.v2.rules import calibrate
from training.v2 import objective
RUN=BASE/'runs/pb2_rules_v4_first'
if (RUN/'prepared_config.json').exists():raise RuntimeError('Immutable prepared experiment already exists')
cfg=json.loads((BASE/'runs/pb2_rules_v3_balanced/config.json').read_text())
cfg.update(version='pb2_interpretable_fuzzy_ddpg_v4_first',seed=2026111741)
cfg['scene']['maxTime']=.8
cfg['planner'].update(initialBatchSize=20,numInitialCollisionChecks=15,rgg_eta=1.001)
# Membership calibration is fitted to this small-initial-batch development panel,
# with no changes to raw G/L/I, action ranges or rule structure.
probes=[json.loads(p.read_text()) for p in (RUN/'small_batch_probe').glob('n20_c15_s*.json')]
for kind in ['B','K']:
 obs=[e['observation'] for p in probes for e in p['trace'] if e['kind']==kind]
 cfg['actor']['calibration'][kind]=calibrate(obs)
cfg['actor']['calibration_source']='v4 small_batch_probe n20_c15, four development seeds, genuine raw observations'
cfg['reward'].update(version='first_solution_v4',budget_seconds=.8,quality_sharpness=20.,
 success_impulse=0.,first_solution_quality_weight=5.,quality_gain_weight=.4,
 target_impulse=.5,quality_time_weight=.25,terminal_quality_weight=.1,
 running_cost_weight=.1,failure_terminal=-2.,absolute_remaining_return_bound=12.)
cfg['learning'].update(discount_budget_seconds=.08,initial_action_prior={'B':55.,'K':1.5},
 initial_consequent_logit_spread=2.,actor_lr_by_branch={'B':.0002,'K':.0004},
 membership_lr_by_branch={'B':.00005,'K':.00005},
 initialization_reason='Independent random fuzzy actors/critics/replay; broad consequents, small initial batch and early first-quality objective; no action variation reward')
cfg['experiment'].update(episodes=768,pilot_episodes=192,training_seed_start=810000,
 development_seeds=list(range(130030,130038)),independent_seeds=[],
 demo_seed_candidates=[98005]+list(range(130040,130072)),
 selection='pilot outcome ranking only; delivery requires joint actual GUI trajectory gate at 0.15 seconds',
 min_development_successes=8)
cfg['demo_acceptance']=dict(window=.15,first_cost_max=1.05*cfg['reward']['reference_cost'],
 min_B_commits=3,min_distinct_B=3,min_B_span=30,min_distinct_requested_K=3,min_psi_span=.3,
 min_baseline_first_cost_ratio=1.05,min_first_time_gap=.01,min_relative_time_lead=.15,
 min_baseline_relative_improvement=.02,repeats=5)
scene={k:v for k,v in cfg['scene'].items() if k not in ('name','free_volume')};scene['objective']='defaultPathLength'
write(RUN/'deployment_context.json',{'context':{cfg['scene']['name']:scene}})
cfg['geometry_sha256']=sha(RUN/'deployment_context.json')
write(RUN/'prepared_config.json',cfg)
# Validate partition additivity and the intended ordering before starting training.
events=[{'time':.04,'seq':2,'cost':.99},{'time':.12,'seq':7,'cost':.86},{'time':.21,'seq':12,'cost':.84}]
bounds=[(0.,-1),(.04,1),(.04,3),(.12,7),(.25,15),(.8,math.inf)]
whole=objective.score(events,cfg)
parts=sum(objective.discount(a[0],cfg)*objective.reward_interval(events,a,b,cfg,i==len(bounds)-2)
 for i,(a,b) in enumerate(zip(bounds,bounds[1:])))
assert abs(whole-parts)<1e-12
examples={
 'early_good':[{'time':.05,'seq':1,'cost':.84}],
 'late_good':[{'time':.10,'seq':1,'cost':.84}],
 'early_bad_then_good':[{'time':.03,'seq':1,'cost':.99},{'time':.13,'seq':2,'cost':.84}],
 'fast_bad':[{'time':.02,'seq':1,'cost':1.05}]}
scores={k:objective.score(v,cfg) for k,v in examples.items()}
assert scores['early_good']>scores['late_good']>scores['early_bad_then_good']>scores['fast_bad']
write(RUN/'reward_validation.json',dict(partition_error=abs(whole-parts),scores=scores))
# Preserve the complete current source state and identities for reproducibility.
paths=[ROOT/'visualization/training/v2/train.py',ROOT/'visualization/training/v2/objective.py',
 ROOT/'visualization/training/v2/rules.py',ROOT/'visualization/training/cpp/worker.cpp',
 ROOT/'ddpg_training/scripts/prepare.py',ROOT/'ddpg_training/src/runtime.py']
paths+=list((ROOT/'ompl/pdt/src/factories/learned_flit/core_v1').rglob('*.cpp'))
paths+=list((ROOT/'ompl/pdt/src/factories/learned_flit/core_v1').rglob('*.h'))
paths+=list((ROOT/'ddpg_training/build/generated/overlay').rglob('*.cpp'))
paths+=list((ROOT/'ddpg_training/build/generated/overlay').rglob('*.h'))
identities={}
for p in paths:
 dest=RUN/'source_snapshot'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes());identities[str(p.relative_to(ROOT))]=sha(p)
for p in [BASE/'build/pa2_worker',ROOT/'ompl/pdt/build-fuzzy/bin/visualization',ROOT/'ompl/pdt/build-fuzzy/bin/learned_flit_comparison']:
 identities[str(p.relative_to(ROOT))]=sha(p)
write(RUN/'source_binary_identity.json',identities)
print('PREPARED_V4',cfg['planner'],scores,flush=True)
