"""Validate continuation and measurement identities before allocating training."""
import argparse
from pathlib import Path
import subprocess
import torch

from ddpg_training.src import evaluation, objective, runtime
from ddpg_training.src.common import BASE, BUILD, ROOT, config, environment, identity, panels, run_json, sha, timing_lock, write
from ddpg_training.src.optimization import inherit
from ddpg_training.src.training import agents_from, load_checkpoint, save_checkpoint


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--evidence',required=True)
    args=parser.parse_args()
    cfg=config(args.config)
    evidence=Path(args.evidence).resolve(); evidence.mkdir(parents=True,exist_ok=False)
    with (evidence/'tests.log').open('x') as log:
        subprocess.run(['python3','-m','unittest','discover','-s','ddpg_training/tests','-v'],
            cwd=ROOT,env=environment(),stdout=log,stderr=subprocess.STDOUT,check=True)
    with timing_lock():
        seeds=panels(cfg,2026111406)
        agents=agents_from(cfg,seeds)
        origin=inherit(agents,cfg,ROOT/cfg['continuation']['parent_checkpoint'])
        write(evidence/'origin.json',origin)
        checkpoint=evidence/'roundtrip.pt'
        save_checkpoint(checkpoint,origin['episode'],agents,cfg,seeds)
        other=agents_from(cfg,seeds)
        load_checkpoint(checkpoint,other,cfg,seeds)
        for kind in agents:
            names=['actor','critic','target_actor','target_critic']
            if agents[kind].anchor_actor is not None:names.append('anchor_actor')
            for name in names:
                for p,q in zip(getattr(agents[kind],name).parameters(),getattr(other[kind],name).parameters()):
                    torch.testing.assert_close(p,q,rtol=0,atol=0)
            if agents[kind].updates != other[kind].updates or agents[kind].replay.size != other[kind].replay.size:
                raise RuntimeError('Continuation lost learning state')
        del other
        frozen=evaluation.freeze_benchmark(cfg)
        write(evidence/'native_context.json',frozen['source'])
        parent=ROOT/'ddpg_training/runs/pa8_ddpg_v3_5/exports/ep000256.bin'
        calibration=run_json([BUILD/'paper_training_worker','--calibrate',parent])
        write(evidence/'calibration.json',calibration)
        smoke=[]
        for i,seed in enumerate((2178453401,1934364211)):
            result=runtime.episode(cfg,seed,agents,257,calibration,evidence/('smoke_%d.log'%i),
                evidence/'native_context.json',explore=False)
            write(evidence/('smoke_%d.json'%i),result)
            rows=objective.transitions(result,cfg)
            smoke.append({'seed':seed,'valid':result['valid'],'B_calls':result['B_calls'],
                'K_calls':result['K_calls'],'J':objective.score(result['solutions'],cfg),
                'transitions':{k:len(v) for k,v in rows.items()}})
        write(evidence/'complete.json',{'passed':True,'smoke':smoke,'formal_replay_changed':False})
        write(BASE/'review/optimization_20261114/readiness.json',{'passed':True,
            'identity':identity(),'specification_sha256':sha(args.config),
            'tests_log_sha256':sha(evidence/'tests.log'),'evidence':str(evidence)},replace=True)
        print('Continuation validation passed:',evidence,flush=True)


if __name__=='__main__': main()
