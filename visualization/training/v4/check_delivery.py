"""Load the exact delivered standalone configs through the GUI data thread."""
import json,subprocess,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1];sys.path[:0]=[str(BASE.parent),str(ROOT)]
from training.v3.compare import read,write,sha
run=BASE/'runs/pb2_rules_v4_probe5';folder=run/'final_config_checks';folder.mkdir(exist_ok=True);reports=[]
for role in ['flit','eit','fit','rrtconnect']:
 original=run/'demo'/f'{role}.json';cfg=read(original)
 assert cfg['experiment']['maxIterations']==240000
 cfg['experiment'].update(compatibilityFrames=30000,compatibilityTimeSeconds=.16,compatibilityOutput=str(folder/f'{role}_trace.json'))
 path=folder/f'{role}_probe.json';write(path,cfg)
 p=subprocess.run([str(ROOT/'ompl/pdt/build-fuzzy/bin/visualization_compatibility_check'),'-c',str(path)],capture_output=True,text=True,cwd=ROOT/'ompl/pdt/build-fuzzy',timeout=60)
 (folder/f'{role}.log').write_text(p.stdout+p.stderr)
 assert p.returncode==0,p.stdout+p.stderr
 r=read(folder/f'{role}_trace.json');rows=[x for x in r['frames'] if x['time']<=.15];events=[];previous=float('inf')
 for x in rows:
  if x['cost'] is not None and x['cost']<previous:events.append({'time':x['time'],'cost':x['cost']});previous=x['cost']
 assert events and r['valid'] and r['frames'][-1]['time']>=.16
 reports.append(dict(role=role,config_sha256=sha(original),events=events,valid=True))
 print('DELIVERY_CONFIG_OK',role,events,flush=True)
write(folder/'summary.json',reports)
lock=read(run/'demo_selection_lock.json')
for name,d in lock['configurations'].items():assert sha(d['path'])==d['sha256']
assert sha(lock['model'])==lock['model_sha256']
print('DELIVERY_LOCK_HASHES_OK',flush=True)
