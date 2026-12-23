"""Check export/native parity, learnable parameters and reward credit boundaries."""
import json
import math
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch

BASE = Path(__file__).resolve().parents[1]
ROOT = next(parent for parent in BASE.parents
            if (parent/'ompl/pdt').is_dir() and (parent/'ddpg_training').is_dir())
sys.path[:0] = [str(BASE.parent), str(ROOT)]
from training.v2.train import Agent, make_config, export, write
from training.v2 import objective
from training.src.rules import evaluate_numpy

import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--scene',choices=['PA2','PC2','PD2','PB2'],default='PA2')
parser.add_argument('--run')
args=parser.parse_args()
run=BASE/'runs'/args.run if args.run else None
cfg = make_config(args.scene,run)
out = run/'preflight' if run else BASE/'v2/preflight'
out.mkdir(exist_ok=True)
write(out/'config.json', cfg)
agents = {k: Agent(k, cfg, cfg['seed']+i) for i, k in enumerate(['B', 'K'])}
model = export(out, 0, agents, cfg)
x = np.random.default_rng(440).uniform(0, 1, (1000, 3))
proc = subprocess.run([str(BASE/'build/pa2_worker'), '--lookup', str(model)],
                      input=json.dumps(x.tolist()), capture_output=True, text=True, check=True)
y = np.array(json.loads(proc.stdout)); report = {}
for j, k in enumerate(['B', 'K']):
    expected, w = evaluate_numpy(agents[k].inference, x, True)
    err = float(np.max(np.abs(expected-y[:, j])))
    assert err < 1e-10, (k, err)
    assert np.allclose(w.sum(-1), 1)
    agents[k].actor(torch.tensor(x[:100], dtype=torch.float32)).mean().backward()
    grads = {n: float(p.grad.abs().max()) for n, p in agents[k].actor.named_parameters()}
    assert all(v > 0 for v in grads.values()), grads
    report[k] = dict(Cpp_numpy_error=err, gradient_max=grads,
                     calibration=cfg['actor']['calibration'][k])
events = [dict(time=.2, seq=2, cost=1.2), dict(time=.6, seq=7, cost=1.),
          dict(time=1.3, seq=12, cost=.95)]
H=cfg['scene']['maxTime']
for event in events: event['time']*=H/1.5
whole = objective.score(events, cfg)
bounds = [(0., -1), (.2*H/1.5, 1), (.2*H/1.5, 3), (.8*H/1.5, 8), (H, math.inf)]
parts = sum(objective.discount(a[0], cfg)*objective.reward_interval(
    events, a, b, cfg, i == len(bounds)-2) for i, (a, b) in enumerate(zip(bounds, bounds[1:])))
assert abs(whole-parts) < 1e-12, (whole, parts)
report['reward_partition_error'] = abs(whole-parts)
write(out/'validation.json', report)
print({k: report[k]['Cpp_numpy_error'] for k in ['B', 'K']}, 'reward partition', abs(whole-parts))
print('PREFLIGHT_OK')
