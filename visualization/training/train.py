"""Independent PA2 fuzzy-DDPG experiment with recorded episodes and checkpoints.

The deployed actor is a direct TSK inference engine, not a sampled lookup table.
No reward is given for action variation or for deliberately delaying a solution.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

BASE = Path(__file__).resolve().parent
ROOT = next(parent for parent in BASE.parents
            if (parent/'ompl/pdt').is_dir() and (parent/'ddpg_training').is_dir())
sys.path[:0] = [str(BASE.parent), str(ROOT)]
from training.probe import config, context_file
from training.src.rules import RuleActor, Critic, evaluate_numpy, RULES
from ddpg_training.src import objective, runtime

runtime.BUILD = BASE/'build'
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_config():
    cfg=config(width=.03,offset=.18,initial=20,horizon=.35)
    cfg.update(version='pa2_interpretable_fuzzy_ddpg_v1',
        actor=dict(type='zero_order_TSK',rules=RULES,inputs=['global_invalid_ratio',
            'branch_local_invalid_ratio','raw_informed_measure'],
            center_intervals=[[0,.30],[.35,.65],[.70,1]],sigma_bounds=[.08,.45],
            learn=['ordered_centers','positive_widths','bounded_rule_consequents']),
        reward=dict(budget_seconds=.35,distance_lower_bound=.70,success_impulse=2.,
            solved_time_weight=1.,quality_time_weight=3.,terminal_quality_weight=2.,
            failure_terminal=-2.,absolute_remaining_return_bound=10.),
        learning=dict(discount_per_budget=.97,discount_budget_seconds=.35,
            critic_context=['remaining_fraction','log_q_fraction'],critic_q_normalization_max=100000,
            critic_lr=.001,actor_lr=.0003,membership_lr=.00008,batch_size=128,
            warmup_episodes=32,critic_warmup_updates=128,mc_auxiliary_weight=.5,
            B_updates_per_episode=12,K_updates_per_episode=24,K_n_step=8,tau=.005),
        experiment=dict(episodes=384,checkpoint_every=64,development_seeds=list(range(92000,92008)),
            independent_seeds=list(range(93000,93024)),selection='success_then_normalized_quality_then_J',
            baselines=['same_rule_actor_before_training'],external_algorithm_comparisons=False),
        seed=2026111602,
        timing=dict(training='active_native_time_excludes_python_and_IPC',
            lookup_cost='measured_direct_Cpp_TSK_before_training',
            display='iteration_playback_separate_from_training_clock'),
        notes=['fixed_map_same_for_training_and_visualization',
            'full_pre_and_post_first_solution_learning','fresh_weights_no_old_model_warm_start',
            'no_reward_for_action_variation','final_visual_style_adjusted_after_user_review'])
    return cfg


class Agent:
    def __init__(self,kind,cfg,seed):
        self.kind,self.cfg=kind,cfg
        self.rng=np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.lo,self.hi=(20.,200.) if kind=='B' else (1.,6.)
        self.actor=RuleActor(self.lo,self.hi)
        self.critic=Critic()
        self.target_actor=copy.deepcopy(self.actor).requires_grad_(False)
        self.target_critic=copy.deepcopy(self.critic).requires_grad_(False)
        l=cfg['learning']
        self.actor_optimizer=torch.optim.Adam([
            dict(params=[self.actor.raw_consequents],lr=l['actor_lr']),
            dict(params=[self.actor.raw_centers,self.actor.raw_widths],lr=l['membership_lr'])])
        self.critic_optimizer=torch.optim.Adam(self.critic.parameters(),lr=l['critic_lr'])
        self.memory=[];self.updates=0;self.actor_updates=0

    def action(self,observation,episode,explore=True):
        if explore and episode<=self.cfg['learning']['warmup_episodes']:
            value=self.rng.uniform(self.lo,self.hi)
        else:
            with torch.no_grad():
                value=self.actor(torch.tensor(observation,dtype=torch.float32)[None]).item()
            if explore:
                frac=np.clip((episode-32)/300,0,1)
                value+=self.rng.normal(0,(.12*(1-frac)+.025*frac)*(self.hi-self.lo))
        value=float(np.clip(value,self.lo,self.hi))
        return float(math.floor(value+.5)) if self.kind=='B' else value

    def update(self,rows,episode):
        rows=objective.with_monte_carlo_returns(rows)
        rows=objective.n_step(rows,8 if self.kind=='K' else 1)
        self.memory.extend(rows)
        if len(self.memory)>200000:self.memory=self.memory[-200000:]
        if episode<=32 or len(self.memory)<128 or not rows:return {}
        count=min(12 if self.kind=='B' else 24,max(1,len(rows)))
        losses=[]
        for _ in range(count):
            batch=[self.memory[i] for i in self.rng.integers(0,len(self.memory),size=128)]
            def tensor(key):return torch.tensor(np.asarray([r[key] for r in batch]),dtype=torch.float32)
            obs,nxt=tensor('observation'),tensor('next_observation')
            ctx,nctx=tensor('critic_context'),tensor('next_critic_context')
            action=(tensor('action')[:,None]-self.lo)/(self.hi-self.lo)
            rew,discount,done=tensor('reward')[:,None],tensor('discount')[:,None],tensor('done')[:,None]
            mc=tensor('monte_carlo_return')[:,None]
            with torch.no_grad():
                na=(self.target_actor(nxt)-self.lo)/(self.hi-self.lo)
                target=rew+discount*(1-done)*self.target_critic(nxt,na,nctx)
            pred=self.critic(obs,action,ctx)
            loss=nn.functional.smooth_l1_loss(pred,target)+.5*nn.functional.smooth_l1_loss(pred,mc)
            self.critic_optimizer.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(),5.);self.critic_optimizer.step()
            self.updates+=1
            actor_loss=None
            if self.updates>128:
                self.critic.requires_grad_(False)
                actor_loss=-self.critic(obs,(self.actor(obs)-self.lo)/(self.hi-self.lo),ctx).mean()
                self.actor_optimizer.zero_grad();actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(),5.);self.actor_optimizer.step()
                self.critic.requires_grad_(True);self.actor_updates+=1
            with torch.no_grad():
                for online,target_net in ((self.actor,self.target_actor),(self.critic,self.target_critic)):
                    for p,t in zip(online.parameters(),target_net.parameters()):t.lerp_(p,.005)
            if not torch.isfinite(loss) or any(not torch.isfinite(p).all() for p in self.actor.parameters()):
                raise RuntimeError('Nonfinite training value')
            losses.append(float(loss))
        return dict(critic_loss_mean=float(np.mean(losses)),critic_updates=self.updates,
            actor_updates=self.actor_updates,replay_size=len(self.memory))


def export(run,episode,agents,cfg):
    path=run/'exports'/('ep%06d.model'%episode)
    document=dict(format='flit_explicit_tsk_v1',rule_order=RULES,
        controllers={k:a.actor.export() for k,a in agents.items()})
    write(path,document)
    meta=dict(kind='flit_explicit_fuzzy_ddpg_v1',inference_contract='fuzzy_rules_ddpg_v1',
        version=cfg['version'],episode=episode,observation_version='flit_observation_v1',
        scene={k:v for k,v in cfg['scene'].items() if k in ('objective','goalType','dimensions','boundarySideLengths','collisionCheckResolution')},
        planner=cfg['planner'],table_sha256=sha(path),
        action_bounds={'B':[20,200],'K':[1,6]},B_round='floor(value+0.5)',
        inference='direct_normalized_product_TSK_no_tensor_interpolation',
        model_format='JSON float64 parameters exported from float32 training',
        inputs=cfg['actor']['inputs'],training_config_sha256=sha(run/'config.json'))
    write(str(path)+'.json',meta)
    return path


def summary(result,cfg):
    H=cfg['scene']['maxTime'];sol=[s for s in result['solutions'] if s['time']<=H]
    first=sol[0]['time'] if sol else None
    quality=.7/sol[-1]['cost'] if sol else 0.
    actions={k:[d['action'] for d in result['trace'] if d['kind']==k] for k in ('B','K')}
    return dict(seed=result['seed'],success=bool(sol),valid=result['valid'],first_time=first,
        first_cost=sol[0]['cost'] if sol else None,final_cost=sol[-1]['cost'] if sol else None,
        quality=quality,J=objective.score(result['solutions'],cfg),solutions=len(sol),
        B_calls=result['B_calls'],K_calls=result['K_calls'],
        B_before=sum(d['kind']=='B' and (first is None or d['time']<first) for d in result['trace']),
        B_range=[min(actions['B']),max(actions['B'])] if actions['B'] else None,
        psi_range=[min(actions['K']),max(actions['K'])] if actions['K'] else None)


def evaluate(run,episode,agents,cfg,context,seeds,panel):
    directory=run/panel/('ep%06d'%episode);directory.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in seeds:
        result=runtime.episode(cfg,seed,agents,episode,calibration, directory/('%s.log'%seed),context,False)
        write(directory/('%s.json'%seed),result);rows.append(summary(result,cfg))
    value=dict(episode=episode,runs=rows,successes=sum(r['success'] for r in rows),
        mean_quality=float(np.mean([r['quality'] for r in rows])),
        mean_J=float(np.mean([r['J'] for r in rows])),
        median_B_calls=float(np.median([r['B_calls'] for r in rows])),
        median_K_calls=float(np.median([r['K_calls'] for r in rows])))
    write(directory/'summary.json',value)
    print('EVAL',json.dumps({k:v for k,v in value.items() if k!='runs'}),flush=True)
    return value


def checkpoint(run,episode,agents,cfg):
    data=dict(episode=episode,config_sha256=sha(run/'config.json'),torch_rng=torch.get_rng_state(),agents={})
    for k,a in agents.items():
        data['agents'][k]={name:getattr(a,name).state_dict() for name in
            ('actor','critic','target_actor','target_critic','actor_optimizer','critic_optimizer')}
        data['agents'][k].update(memory=a.memory,updates=a.updates,actor_updates=a.actor_updates,
            rng=a.rng.bit_generator.state)
    path=run/'checkpoints'/('ep%06d.pt'%episode);path.parent.mkdir(exist_ok=True)
    tmp=path.with_suffix('.tmp');torch.save(data,tmp);tmp.replace(path)
    return path


def main():
    global calibration
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='pa2_rules_v1')
    parser.add_argument('--episodes',type=int,default=384);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();run=BASE/'runs'/args.run;run.mkdir(parents=True,exist_ok=True)
    cfg=make_config();cfg['experiment']['episodes']=args.episodes
    if (run/'config.json').exists():
        old=json.loads((run/'config.json').read_text())
        if old!=cfg:raise RuntimeError('Frozen run config differs; use a new run')
        if not args.resume:raise RuntimeError('Existing run; use --resume')
    else:write(run/'config.json',cfg)
    context=context_file(cfg,run/'native_context.json')
    # Direct native TSK timings are measured once before collecting training data.
    calibration_path=run/'calibration.json'
    agents={k:Agent(k,cfg,cfg['seed']+i) for i,k in enumerate(('B','K'))}
    export(run,0,agents,cfg)
    if calibration_path.exists():calibration=json.loads(calibration_path.read_text())
    else:
        import subprocess
        process=subprocess.run([str(BASE/'build/pa2_worker'),'--calibrate',str(run/'exports/ep000000.model')],
            capture_output=True,text=True,check=True)
        calibration=json.loads(process.stdout);write(calibration_path,calibration)
    start=0;candidates=[]
    if args.resume:
        latest=sorted((run/'checkpoints').glob('ep*.pt'))[-1]
        data=torch.load(latest,map_location='cpu',weights_only=False)
        if data['config_sha256']!=sha(run/'config.json'):raise RuntimeError('Resume config mismatch')
        for k,a in agents.items():
            state=data['agents'][k]
            for name in ('actor','critic','target_actor','target_critic','actor_optimizer','critic_optimizer'):
                getattr(a,name).load_state_dict(state[name])
            for name in ('memory','updates','actor_updates'):setattr(a,name,state[name])
            a.rng.bit_generator.state=state['rng']
        torch.set_rng_state(data['torch_rng']);start=data['episode']
        candidates=[json.loads(p.read_text()) for p in sorted((run/'development').glob('ep*/summary.json'))]
    else:
        checkpoint(run,0,agents,cfg)
        candidates.append(evaluate(run,0,agents,cfg,context,cfg['experiment']['development_seeds'],'development'))
    for ep in range(start+1,args.episodes+1):
        begun=time.time()
        result=runtime.episode(cfg,100000+ep,agents,ep,calibration,
            run/'logs'/('ep%06d.log'%ep),context,True)
        rows=objective.transitions(result,cfg)
        updates={k:a.update(rows[k],ep) for k,a in agents.items()}
        write(run/'episodes'/('ep%06d.json'%ep),dict(result=result,summary=summary(result,cfg),learning=updates))
        if ep%8==0:
            print('TRAIN',ep,json.dumps(summary(result,cfg)),'updates',
                {k:(a.updates,a.actor_updates) for k,a in agents.items()},'wall',round(time.time()-begun,2),flush=True)
        write(run/'progress.json',dict(episode=ep,total=args.episodes,
            updates={k:dict(critic=a.updates,actor=a.actor_updates) for k,a in agents.items()}))
        if ep%64==0 or ep==args.episodes:
            checkpoint(run,ep,agents,cfg);export(run,ep,agents,cfg)
            candidates.append(evaluate(run,ep,agents,cfg,context,cfg['experiment']['development_seeds'],'development'))
    # Development panel only: independent seeds never choose checkpoint or map.
    trained=[]
    eligibility=[]
    for c in candidates:
        if c['episode']==0:continue
        data=torch.load(run/'checkpoints'/('ep%06d.pt'%c['episode']),weights_only=False)
        counts={k:data['agents'][k]['actor_updates'] for k in ('B','K')}
        eligible=all(n>0 for n in counts.values())
        eligibility.append(dict(episode=c['episode'],actor_updates=counts,eligible=eligible))
        if eligible:trained.append(c)
    if not trained:raise RuntimeError('No checkpoint has trained both actors')
    selected=max(trained,key=lambda c:(c['successes'],c['mean_quality'],c['mean_J'],-c['episode']))
    write(run/'selection.json',dict(selected=selected,candidates=candidates,eligibility=eligibility,
        rule=cfg['experiment']['selection'],eligibility_rule='both_actors_have_nonzero_gradient_updates'))
    chosen=selected['episode'];data=torch.load(run/'checkpoints'/('ep%06d.pt'%chosen),weights_only=False)
    for k,a in agents.items():a.actor.load_state_dict(data['agents'][k]['actor'])
    independent=evaluate(run,chosen,agents,cfg,context,cfg['experiment']['independent_seeds'],'independent')
    write(run/'training_complete.json',dict(episodes=args.episodes,selected_episode=chosen,
        model=str(run/'exports'/('ep%06d.model'%chosen)),independent=independent,
        updates={k:dict(critic=a.updates,actor=a.actor_updates) for k,a in agents.items()},
        status='trained_pending_native_deployment_validation'))


calibration=None
if __name__=='__main__':main()
