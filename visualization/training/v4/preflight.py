"""C++/NumPy policy parity and nonzero gradients for each independent pilot."""
import argparse,json,subprocess,sys
from pathlib import Path
import numpy as np,torch
BASE=Path(__file__).resolve().parents[1];ROOT=BASE.parents[1]
sys.path[:0]=[str(BASE.parent),str(ROOT)]
from training.v2.train import Agent,export,write
from training.src.rules import evaluate_numpy
p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args()
run=BASE/'runs'/args.run;out=run/'preflight';out.mkdir(exist_ok=True)
cfg=json.loads((run/'prepared_config.json').read_text());write(out/'config.json',cfg)
agents={k:Agent(k,cfg,cfg['seed']+i) for i,k in enumerate(['B','K'])};model=export(out,0,agents,cfg)
x=np.random.default_rng(20261117).uniform(0,1,(1000,3))
p=subprocess.run([str(BASE/'build/pa2_worker'),'--lookup',str(model)],input=json.dumps(x.tolist()),capture_output=True,text=True,check=True)
y=np.array(json.loads(p.stdout));report={}
for i,k in enumerate(['B','K']):
 err=float(np.max(np.abs(evaluate_numpy(agents[k].inference,x)-y[:,i])));assert err<1e-10
 agents[k].actor(torch.tensor(x,dtype=torch.float32)).mean().backward()
 grads={n:float(v.grad.abs().max()) for n,v in agents[k].actor.named_parameters()};assert all(v>0 for v in grads.values())
 report[k]={'cpp_numpy_error':err,'gradients':grads}
write(out/'validation.json',report);print('PREFLIGHT_OK',report,flush=True)
