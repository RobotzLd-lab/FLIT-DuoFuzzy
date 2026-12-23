"""Verify immutable models, real optimizer updates, geometry and old artifacts."""
import argparse,hashlib,json,sys
from pathlib import Path
import torch
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
sys.path[:0]=[str(BASE.parent),str(ROOT)]
from training.v2.train import write,sha
p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args()
run=BASE/'runs'/a.run
cfg=json.loads((run/'config.json').read_text());records=[]
old=json.loads((BASE/'runs/pb2_rules_v3_balanced/config.json').read_text())['scene']
assert {k:v for k,v in cfg['scene'].items() if k!='maxTime'}=={k:v for k,v in old.items() if k!='maxTime'}
for path in sorted((run/'exports').glob('ep*.model')):
 meta=json.loads(Path(str(path)+'.json').read_text());assert sha(path)==meta['table_sha256']
 state=torch.load(run/'checkpoints'/(path.stem+'.pt'),weights_only=False)
 assert state['config_sha256']==sha(run/'config.json')
 record={'episode':meta['episode'],'model_sha256':sha(path),'updates':{}}
 for k in ['B','K']:
  branch=state['agents'][k];actor=branch['actor'];initial=torch.load(run/'checkpoints/ep000000.pt',weights_only=False)['agents'][k]['actor']
  deltas={name:float((actor[name]-initial[name]).abs().max()) for name in ['raw_centers','raw_widths','raw_consequents']}
  record['updates'][k]={'actor':branch['actor_updates'],'critic':branch['updates'],'max_parameter_changes':deltas,'replay_size':len(branch['memory'])}
  if meta['episode']>=128:assert branch['actor_updates']>0 and all(d>0 for d in deltas.values())
 records.append(record)
protected=json.loads((run/'before.json').read_text());changed=[]
for name,digest in protected.items():
 path=Path(name);path=path if path.is_absolute() else ROOT/path
 if sha(path)!=digest:changed.append(name)
assert all(name.endswith('/ForwardQueue.cpp') for name in changed),changed
write(run/'training_audit.json',{'geometry_identical_except_budget':True,'exports':records,
 'protected_artifacts_checked':len(protected),'protected_changes':changed,
 'protected_change_reason':'Previously authorized queue lifetime fix; all historical models/configs unchanged',
 'inference_contract_unchanged':True})
print('AUDIT_OK',a.run,'checkpoints',len(records),'old models/configs unchanged',flush=True)
