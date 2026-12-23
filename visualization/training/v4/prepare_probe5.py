"""Independent pilot with a five-sample probe before the first adaptive B batch."""
import copy,json,sys,shutil
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
sys.path[:0]=[str(BASE.parent),str(ROOT)]
from training.probe import context_file,Constant
from training.v2.train import runtime,write,sha
from training.v2.rules import calibrate
old=BASE/'runs/pb2_rules_v4_first';run=BASE/'runs/pb2_rules_v4_probe5'
if (run/'prepared_config.json').exists():raise RuntimeError('Immutable experiment already exists')
run.mkdir(exist_ok=True);cfg=json.loads((old/'prepared_config.json').read_text())
cfg['version']='pb2_interpretable_fuzzy_ddpg_v4_probe5';cfg['seed']=2026111742
cfg['planner']['initialBatchSize']=5
cfg['learning']['initial_action_prior']['B']=130.
cfg['experiment'].update(training_seed_start=820000,pilot_episodes=192,development_seeds=list(range(130030,130038)))
probes=[];folder=run/'initial_probe';folder.mkdir(exist_ok=True)
for seed in range(130024,130028):
 c=copy.deepcopy(cfg);c['scene']['maxTime']=.4;ctx=context_file(c,folder/f'{seed}_context.json')
 r=runtime.episode(c,seed,{'B':Constant(130),'K':Constant(1.3)},0,{'B_lookup_seconds':1e-6,'K_lookup_seconds':1e-6},folder/f'{seed}.log',ctx,False)
 write(folder/f'{seed}.json',r);probes.append(r)
 assert r['valid'] and r['solutions']
 b=next(e for e in r['trace'] if e['kind']=='B')
 assert b['time']<r['solutions'][0]['time']
 print('PROBE5',seed,'first_B',b['time'],'first',r['solutions'][0],flush=True)
for kind in ['B','K']:
 observations=[e['observation'] for r in probes for e in r['trace'] if e['kind']==kind]
 cfg['actor']['calibration'][kind]=calibrate(observations)
cfg['actor']['calibration_source']='v4_probe5 initial_probe, four development seeds, actual observations after five accepted probe samples; raw definitions unchanged'
scene={k:v for k,v in cfg['scene'].items() if k not in ('name','free_volume')};scene['objective']='defaultPathLength'
write(run/'deployment_context.json',{'context':{cfg['scene']['name']:scene}})
cfg['geometry_sha256']=sha(run/'deployment_context.json');write(run/'prepared_config.json',cfg)
shutil.copytree(old/'source_snapshot',run/'source_snapshot',dirs_exist_ok=True)
shutil.copy2(old/'source_binary_identity.json',run/'source_binary_identity.json')
shutil.copy2(old/'reward_validation.json',run/'reward_validation.json')
shutil.copy2(old/'before.json',run/'before.json')
shutil.copy2(old/'baseline_planner_configs.json',run/'baseline_planner_configs.json')
write(run/'control_participation.json',{'initial_probe_samples':5,'initial_probe_origin':'actual fixed random samples; never zero observations','B_before_first_solution':4,'tested_seeds':list(range(130024,130028)),'fresh_initialization':True,'parent_configuration':str(old/'prepared_config.json')})
print('PREPARED_PROBE5',flush=True)
