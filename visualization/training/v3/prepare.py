"""Freeze a new PB2 performance experiment using shared v2 training machinery."""
import copy,json,math,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=next(p for p in BASE.parents if (p/'ompl/pdt').is_dir())
sys.path[:0]=[str(BASE.parent),str(ROOT)]
from training.v3.compare import RUN,read,write,sha
from training.v2.train import Agent,export
from training.v2.rules import calibrate
from training.v2 import objective
import numpy as np
import torch,subprocess

old=BASE/'runs/pb2_rules_v2';cfg=read(old/'config.json')
settings=read(RUN/'parameter_screen/selected.json')['options']
actions=read(RUN/'action_screen/selected.json');reference=read(actions['model'])
cfg.update(version='pb2_interpretable_fuzzy_ddpg_v3',profile='performance-v3',seed=2026111703)
if RUN.name.endswith('costfirst'):
 cfg.update(version='pb2_interpretable_fuzzy_ddpg_v3_costfirst',seed=2026111713)
cfg['scene']['maxTime']=.4
cfg['planner'].update(settings)
cfg['reward'].update(version='early_quality_v3',budget_seconds=.4,reference_cost=.8283870398892779,
 reference_source='best validated v2 holdout path; best-known reference, not a proof of global optimality',
 quality_sharpness=8.,success_impulse=.2,quality_gain_weight=1.5,target_impulse=1.,quality_targets=[.05,.02],
 quality_time_weight=2.,terminal_quality_weight=.3,running_cost_weight=.05,failure_terminal=-2.,absolute_remaining_return_bound=10.)
cfg['learning'].update(discount_per_budget=.5,discount_budget_seconds=.12,
 initial_action_prior={'B':float(np.clip(reference['controllers']['B']['consequents'][0],60,160)),
                       'K':float(np.clip(reference['controllers']['K']['consequents'][0],1.5,4.5))},
 prior_source='empirical constant-action screen, clipped away from saturated sigmoid bounds; independently randomized 27 consequents')
cfg['experiment'].update(episodes=768,pilot_episodes=128,development_seeds=list(range(120030,120038)),
 independent_seeds=list(range(121000,121050)),training_seed_start=500000,preferred_demo_seed=98005,
 demo_seed_candidates=[98005]+list(range(120030,120038)),
 selection='valid_success_and_quality_floor_then_early_quality_return_then_actual_native_comparison_with_visual_review',
 min_development_successes=8,external_algorithm_comparisons=True,visual_review_frames=2400,
 demo_targets={'median_B_calls':6,'median_B_p90_p10':40.,'median_same_q_psi_p90_p10':.8})
if RUN.name.endswith('costfirst'):
 cfg['experiment']['training_seed_start']=600000
# Reuse the calibration of this identical frozen scene. Actors, critics and replay
# are new; no v2 weights/replay or new independent-test observations are imported.
cfg['actor']['calibration_source']='same frozen scene v2 calibration, independent new actors/critics/replay; initial B/K priors from new screen'
scene={k:v for k,v in cfg['scene'].items() if k not in ('name','free_volume')};scene['objective']='defaultPathLength'
write(RUN/'deployment_context.json',{'context':{cfg['scene']['name']:scene}})
cfg['geometry_sha256']=sha(RUN/'deployment_context.json')
write(RUN/'prepared_config.json',cfg)
out=RUN/'preflight';out.mkdir(exist_ok=True);write(out/'config.json',cfg)
agents={k:Agent(k,cfg,cfg['seed']+i) for i,k in enumerate(['B','K'])};model=export(out,0,agents,cfg)
x=np.random.default_rng(20261117).uniform(0,1,(1000,3))
r=subprocess.run([str(BASE/'build/pa2_worker'),'--lookup',str(model)],input=json.dumps(x.tolist()),capture_output=True,text=True,check=True)
y=np.asarray(json.loads(r.stdout));report={}
from training.src.rules import evaluate_numpy
for i,k in enumerate(['B','K']):
 error=float(np.max(np.abs(evaluate_numpy(agents[k].inference,x)-y[:,i])));assert error<1e-10
 agents[k].actor(torch.tensor(x[:100],dtype=torch.float32)).mean().backward()
 grads={n:float(p.grad.abs().max()) for n,p in agents[k].actor.named_parameters()};assert all(v>0 for v in grads.values())
 report[k]={'Cpp_numpy_error':error,'gradient_max':grads}
events=[{'time':.04,'seq':2,'cost':.99},{'time':.12,'seq':7,'cost':.86},{'time':.21,'seq':12,'cost':.84}]
whole=objective.score(events,cfg);bounds=[(0.,-1),(.04,1),(.04,3),(.12,7),(.25,15),(.4,math.inf)]
parts=sum(objective.discount(a[0],cfg)*objective.reward_interval(events,a,b,cfg,i==len(bounds)-2) for i,(a,b) in enumerate(zip(bounds,bounds[1:])))
assert abs(whole-parts)<1e-12
fast=[{'time':.05,'seq':1,'cost':.84}]
late=[{'time':.03,'seq':1,'cost':.99},{'time':.13,'seq':2,'cost':.84}]
assert objective.score(fast,cfg)>objective.score(late,cfg)
report.update(reward_partition_error=abs(whole-parts),fast_quality_score=objective.score(fast,cfg),late_quality_score=objective.score(late,cfg))
write(out/'validation.json',report)
write(RUN/'requirements.json',dict(scope='PB2 first',new_model_separate=True,frozen_geometry_unchanged_except_time_budget=True,
 performance='earlier exact first solution, lower first cost and earlier 2%/5% best-known quality; actual native multi-seed comparison',
 visualization='actual closed-loop B/K and 27-rule grids; preserve all current rendering and synchronized time',
 honest_comparison='unmodified EIT/FIT/RRTConnect configurations; no fabricated jumps, delayed publication or weaker collision checks',
 RRTConnect='ordinary nonanytime baseline; no unrequested restart/smoothing wrapper',
 training=dict(episodes=768,horizon=.4,discount_half_life_seconds=.12),preflight_passed=True))
print('V3_PREFLIGHT_OK',json.dumps(report),flush=True)
