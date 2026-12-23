"""201-cubed float32 tables, native interpolation validation and export identity."""
from pathlib import Path
import os
import struct
import numpy as np
import torch

from .common import BUILD, ROOT, digest, read, run_json, sha, write

N = 201
COUNT = N**3


def native_binary(cfg):
    return BUILD/'paper_benchmark' if cfg['version']=='pa8_fuzzy_ddpg_v3_5' else ROOT/'ompl/pdt/build-fuzzy/bin/benchmark'


def _header(f):
    f.write(b'FLITDP01'+struct.pack('<I',N))


def metadata(path, cfg, role, extra=None):
    value = {'kind':'pa8_fuzzy_ddpg_table_v1','role':role,'version':cfg['version'],
             'reward_version':cfg['reward']['version'],'observation_version':cfg['features']['version'],
             'config_sha256':digest(cfg),'planner':cfg['planner'],
             'scene':{k:v for k,v in cfg['scene'].items() if k in ('objective','goalType','dimensions','boundarySideLengths','collisionCheckResolution')},
             'axis_limits':[0,1],'bins':N,'interpolation':'trilinear','B_round':'floor(value+0.5)',
             'K_table_stores':'psiK','table':str(Path(path).resolve()),'table_sha256':sha(path),
             'native_binary_sha256':sha(native_binary(cfg)),'worker_sha256':sha(BUILD/'paper_training_worker')}
    value.update(extra or {})
    if cfg['version'] != 'pa8_fuzzy_ddpg_v3_5':
        value.update(kind='flit_fuzzy_ddpg_table_v1', inference_contract='fuzzy_ddpg_v1',
                     observation_version='flit_observation_v1')
    if cfg['deployment'].get('inference_contract')=='fuzzy_ddpg_v2':
        value.update(kind='flit_fuzzy_ddpg_table_v2', inference_contract='fuzzy_ddpg_v2',
            action_bounds={'B':[20,200],'K':[1,15]})
    write(str(path)+'.json',value)
    return value


def constant(path, cfg, values=(110,9)):
    if not (20 <= values[0] <= 200 and cfg['network']['tsk_K'][0] <= values[1] <= 15):
        raise ValueError('Fixed diagnostic outside model action contract')
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:
        _header(f)
        for value in values: np.full(COUNT,value,dtype='<f4').tofile(f)
    return metadata(path,cfg,'fixed_diagnostic',{'fixed_actions':list(values)})


def export(path, agents, cfg, episode):
    previous=torch.get_num_threads()
    requested=cfg['deployment'].get('export_cpu_threads',1)
    try:
        if requested!=previous:torch.set_num_threads(requested)
        return _export(path,agents,cfg,episode)
    finally:
        if requested!=previous:torch.set_num_threads(previous)


def _export(path, agents, cfg, episode):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    temporary=path.with_name(path.name+'.partial')
    index=0
    while temporary.exists():
        index+=1;temporary=path.with_name(path.name+'.partial_%03d'%index)
    with temporary.open('xb') as f, torch.no_grad():
        _header(f)
        for kind in ('B','K'):
            agent=agents[kind]
            actor = linearized_actor(agent.actor) if cfg['deployment'].get('export_linearized_conv',False) else agent.actor
            for start in range(0,COUNT,16384):
                ix=np.arange(start,min(COUNT,start+16384))
                obs=np.column_stack((ix//(N*N),(ix//N)%N,ix%N))/(N-1)
                output=actor(torch.from_numpy(agent.state(obs))).numpy().reshape(-1)
                if not np.isfinite(output).all() or np.any(output<agent.lo-1e-4) or np.any(output>agent.hi+1e-4):
                    raise ValueError('Invalid Actor output during table export')
                np.clip(output,agent.lo,agent.hi).astype('<f4').tofile(f)
    os.replace(temporary,path)
    return metadata(path,cfg,'untrained_ep0_actor' if episode==0 else 'trained_checkpoint',
        {'episode':episode,'export_cpu_threads':cfg['deployment'].get('export_cpu_threads',1),
         'export_linearized_conv':cfg['deployment'].get('export_linearized_conv',False)})


def linearized_actor(actor):
    """Evaluate the same length-nine convolutions as explicit affine maps.

    Export only: training and deployed interpolation are unchanged. The usual
    direct-Actor validation checks numerical equivalence after table generation.
    """
    pieces=[]
    for conv in actor.encoder.convs:
        kernel=conv.weight.shape[-1]
        weight=torch.zeros(144,9,dtype=conv.weight.dtype)
        for channel in range(16):
            for position in range(9):
                for offset in range(kernel):
                    column=position+offset-kernel//2
                    if 0<=column<9:
                        weight[channel*9+position,column]=conv.weight.detach()[channel,0,offset]
        pieces.append((weight,conv.bias.detach().repeat_interleave(9)))
    def forward(state):
        encoded=torch.stack([torch.nn.functional.linear(state,w,b).relu() for w,b in pieces]).mean(0)
        return (actor.head(encoded).softmax(-1)*actor.consequents).sum(-1,keepdim=True)
    return forward


def validate_identity(path, cfg):
    m=read(str(path)+'.json')
    if (m['kind'] not in ('pa8_fuzzy_ddpg_table_v1','flit_fuzzy_ddpg_table_v1','flit_fuzzy_ddpg_table_v2') or m['config_sha256']!=digest(cfg) or
            m['table_sha256']!=sha(path) or m['native_binary_sha256']!=sha(native_binary(cfg)) or
            m['worker_sha256']!=sha(BUILD/'paper_training_worker')):
        raise ValueError('Table, native runtime or frozen specification identity changed')
    return m


def validate(path, agents, cfg, observations=None):
    validate_identity(path,cfg)
    if observations is None:
        observations=np.random.default_rng(20261114).uniform(size=(20000,3))
    obs=np.asarray(observations,dtype=float).reshape(-1,3)
    if not len(obs): return {'samples':0,'max_B_error':0.,'max_K_error':0.,'B_round_different_rate':0.}
    max_error=np.zeros(2); Bdifferent=0; Kdifferent=0
    for start in range(0,len(obs),20000):
        part=obs[start:start+20000]
        native=np.asarray(run_json([BUILD/'paper_training_worker','--lookup',path],part.tolist()))
        with torch.no_grad():
            direct=np.column_stack([agents[k].actor(torch.from_numpy(agents[k].state(part))).numpy().reshape(-1)
                                    for k in ('B','K')])
        error=np.max(np.abs(native-direct),axis=0); max_error=np.maximum(error,max_error)
        Bdifferent+=int(np.sum(np.floor(native[:,0]+.5)!=np.floor(direct[:,0]+.5)))
        # Request-count equivalence is assessed with each collected observation's
        # actual q by evaluation.py; q=200 here is a labeled fixed diagnostic.
        scale=cfg['planner']['rgg_eta']*np.e*(1+1/cfg['scene']['dimensions'])*np.log(200)
        Kdifferent+=int(np.sum(np.ceil(scale*native[:,1])!=np.ceil(scale*direct[:,1])))
    result={'samples':len(obs),'max_B_error':float(max_error[0]),'max_K_error':float(max_error[1]),
            'B_round_different_rate':Bdifferent/len(obs),'K_request_different_rate_at_q200':Kdifferent/len(obs)}
    if max_error[0]>cfg['deployment']['max_continuous_B_error'] or max_error[1]>cfg['deployment']['max_psiK_error']:
        raise RuntimeError('Native table validation failed: '+str(result))
    return result
