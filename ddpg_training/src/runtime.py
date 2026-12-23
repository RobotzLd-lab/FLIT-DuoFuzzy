"""Bounded episode protocol; one independent planner process per training seed."""
import json
import os
from pathlib import Path
import select
import subprocess
import time

from .common import BUILD, ROOT, environment


def episode(cfg, seed, agents, episode_number, calibration, log_path, native_context, explore=True):
    request={'scene':cfg['scene'],'planner':cfg['planner'],'mode':'train','seed':seed,
             'calibration':calibration,'trace':True,'native_context_config':str(native_context),
             'action_bounds':{'K':[cfg['network']['tsk_K'][0],cfg['network']['tsk_K'][-1]]}}
    log_path=Path(log_path); log_path.parent.mkdir(parents=True,exist_ok=True)
    if log_path.exists():
        index=1
        while log_path.with_name(log_path.stem+'_attempt%d.log'%index).exists(): index+=1
        log_path=log_path.with_name(log_path.stem+'_attempt%d.log'%index)
    selected=[]; buffer=b''; python_policy_seconds=0.0
    with log_path.open('x') as log:
        process=subprocess.Popen([str(BUILD/'paper_training_worker')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                 stderr=log,env=environment(),cwd=ROOT,bufsize=0)
        def send(value):
            process.stdin.write((json.dumps(value,allow_nan=False)+'\n').encode())
            process.stdin.flush()
        def receive():
            nonlocal buffer
            deadline=time.monotonic()+120
            while b'\n' not in buffer:
                remaining=deadline-time.monotonic()
                if remaining<=0 or not select.select([process.stdout],[],[],remaining)[0]:
                    raise TimeoutError('Planner protocol timed out; inspect '+str(log_path))
                chunk=os.read(process.stdout.fileno(),65536)
                if not chunk: raise RuntimeError('Planner ended without a terminal event; inspect '+str(log_path))
                buffer+=chunk
            line,buffer=buffer.split(b'\n',1)
            return json.loads(line)
        try:
            for agent in agents.values(): agent.z=0.0
            send(request)
            while True:
                event=receive()
                if event['event']=='error': raise RuntimeError('Native planner: '+event['message'])
                if event['event']=='done':
                    process.stdin.close(); process.wait(timeout=10)
                    if process.returncode: raise RuntimeError('Planner failed after terminal event')
                    if len(event['trace'])>len(selected): raise RuntimeError('Unrequested action in trace')
                    for actual, expected in zip(event['trace'],selected):
                        if any(actual[k]!=expected[k] for k in ('seq','kind','action','observation','time')):
                            raise RuntimeError('Executed action differs from requested action')
                    # The final request may be aborted when observation/lookup
                    # consumes the remaining budget. It must not enter replay.
                    if len(selected)-len(event['trace'])>1: raise RuntimeError('Missing executed actions')
                    overhead=event['policy_seconds']-python_policy_seconds
                    if overhead < -1e-5: raise RuntimeError('Policy/communication timing components are inconsistent')
                    event['python_policy_seconds']=python_policy_seconds
                    event['communication_serialization_seconds']=max(0.,overhead)
                    requests={k:sum(r['kind']==k for r in selected) for k in ('B','K')}
                    expected=sum(requests[k]*calibration[k+'_lookup_seconds'] for k in requests)
                    if abs(event['modeled_lookup_seconds']-expected)>1e-10:
                        raise RuntimeError('Native lookup cost does not match actual policy requests')
                    event['policy_requests']=requests
                    event['aborted_final_request']=selected[-1] if len(selected)>len(event['trace']) else None
                    return event
                if event['event']!='decision': raise RuntimeError('Unknown protocol event')
                policy_start=time.perf_counter()
                action=agents[event['kind']].action(event['observation'],episode_number,explore)
                python_policy_seconds+=time.perf_counter()-policy_start
                selected.append(dict(event,action=action))
                send({'seq':event['seq'],'action':action})
        finally:
            if process.stdin and not process.stdin.closed: process.stdin.close()
            if process.poll() is None:
                process.kill(); process.wait(timeout=10)
            process.stdout.close()
