"""Check a prepared performance experiment without mutating its training config."""
import argparse,json,math,subprocess,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1];ROOT=next(p for p in BASE.parents if (p/'ompl/pdt').is_dir());sys.path[:0]=[str(BASE.parent),str(ROOT)]
import numpy as np
import torch
from training.v2.train import Agent,export,write
from training.v2 import objective
from training.src.rules import evaluate_numpy
p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();run=BASE/'runs'/a.run
cfg=json.loads((run/'prepared_config.json').read_text());out=run/'preflight';out.mkdir(exist_ok=True);write(out/'config.json',cfg)
agents={k:Agent(k,cfg,cfg['seed']+i) for i,k in enumerate(['B','K'])};model=export(out,0,agents,cfg)
x=np.random.default_rng(20261117).uniform(0,1,(1000,3))
r=subprocess.run([str(BASE/'build/pa2_worker'),'--lookup',str(model)],input=json.dumps(x.tolist()),capture_output=True,text=True,check=True)
y=np.asarray(json.loads(r.stdout));report={}
for i,k in enumerate(['B','K']):
 error=float(np.max(np.abs(evaluate_numpy(agents[k].inference,x)-y[:,i])));assert error<1e-10
 agents[k].actor(torch.tensor(x[:100],dtype=torch.float32)).mean().backward()
 grads={n:float(p.grad.abs().max()) for n,p in agents[k].actor.named_parameters()};assert all(v>0 for v in grads.values())
 report[k]={'Cpp_numpy_error':error,'gradient_max':grads}
events=[{'time':.04,'seq':2,'cost':.99},{'time':.12,'seq':7,'cost':.86},{'time':.21,'seq':12,'cost':.84}]
bounds=[(0.,-1),(.04,1),(.04,3),(.12,7),(.25,15),(.4,math.inf)]
whole=objective.score(events,cfg)
parts=sum(objective.discount(x[0],cfg)*objective.reward_interval(events,x,y,cfg,i==len(bounds)-2) for i,(x,y) in enumerate(zip(bounds,bounds[1:])))
assert abs(whole-parts)<1e-12
report['reward_partition_error']=abs(whole-parts);write(out/'validation.json',report);print('PREFLIGHT_OK',report,flush=True)
