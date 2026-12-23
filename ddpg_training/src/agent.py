"""Fresh independent DDPG controllers; reuse the audited network definitions."""
import copy
import math
import numpy as np
import torch
from torch import nn

from paper_training.agent import Actor, Critic, fuzzify
from .replay import Replay


def initialize(network, halfwidth):
    for layer in network.modules():
        if isinstance(layer, (nn.Linear, nn.Conv1d)):
            fan_in = layer.weight.shape[1] * (layer.weight.shape[2] if layer.weight.ndim == 3 else 1)
            nn.init.uniform_(layer.weight, -1/math.sqrt(fan_in), 1/math.sqrt(fan_in))
            nn.init.zeros_(layer.bias)
    last = network.head[-1]
    nn.init.uniform_(last.weight, -halfwidth, halfwidth)
    nn.init.uniform_(last.bias, -halfwidth, halfwidth)


class ContextCritic(Critic):
    """Training-only clock and sample-count context; deployed Actor stays 3D."""
    def __init__(self,low,high):
        super().__init__(low,high)
        self.head[0]=nn.Linear(147,64)

    def forward(self,state,action,context):
        action=(action.reshape(-1,1)-self.low)/(self.high-self.low)
        return self.head(torch.cat((self.encoder(state),action,context),dim=-1))


class Agent:
    def __init__(self, kind, cfg, streams):
        self.kind,self.cfg = kind,cfg
        self.context_width=2 if cfg['learning'].get('critic_context') else 0
        self.lo,self.hi = map(float,(cfg['network']['tsk_'+kind][0],cfg['network']['tsk_'+kind][-1]))
        self.explore = np.random.default_rng(streams['explore_'+kind])
        self.monitor_rng = np.random.default_rng(streams['monitor_'+kind])
        with torch.random.fork_rng():
            torch.manual_seed(streams['init_'+kind])
            self.actor = Actor(cfg['network']['tsk_'+kind])
            self.critic = (ContextCritic if self.context_width else Critic)(self.lo,self.hi)
            if cfg['network'].get('critic_hidden_activation','ReLU')=='LeakyReLU':
                for index,layer in enumerate(self.critic.head):
                    if isinstance(layer,nn.ReLU):
                        self.critic.head[index]=nn.LeakyReLU(cfg['network']['critic_negative_slope'])
            for network in (self.actor,self.critic):
                initialize(network,cfg['network']['output_initialization_uniform_halfwidth'])
        self.target_actor = copy.deepcopy(self.actor).requires_grad_(False)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        l=cfg['learning']
        self.anchor_weight=l.get('actor_anchor_weight_each',{}).get(kind,0.)
        self.anchor_actor=copy.deepcopy(self.actor).requires_grad_(False) if self.anchor_weight else None
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=l.get('actor_lr_each',{}).get(kind,l['actor_lr']),
            betas=tuple(l['adam_betas']),eps=l['adam_epsilon'])
        self.critic_optimizer = torch.optim.Adam([
            {'params':[p for p in self.critic.parameters() if p.ndim>1], 'weight_decay':l['critic_weight_decay']},
            {'params':[p for p in self.critic.parameters() if p.ndim==1], 'weight_decay':0}],
            lr=l['critic_lr'],betas=tuple(l['adam_betas']),eps=l['adam_epsilon'])
        self.replay = Replay(l['replay_capacity_each'],streams['replay_'+kind],l['per_alpha'],l['per_priority_epsilon'],
            context_width=self.context_width,monte_carlo=l.get('critic_monte_carlo_weight',0)>0)
        self.updates = self.carry = self.bad_checks = self.flat_action_checks = 0
        self.z = 0.0

    def state(self, observation):
        obs=np.asarray(observation,dtype=np.float64)
        if obs.shape[-1]!=3 or not np.isfinite(obs).all() or np.any(obs < -1e-12) or np.any(obs > 1+1e-12):
            raise ValueError('Invalid raw observation')
        f=self.cfg['features']
        return fuzzify(np.clip(obs,0,1), f['gaussian_centers'], f['gaussian_sigma']).numpy()

    def ready(self, episode):
        l=self.cfg['learning']
        minimum=l.get('minimum_replay_by_controller',{}).get(self.kind,l['minimum_replay_each'])
        return episode>l['warmup_episodes'] and self.replay.size>=minimum

    def action(self, observation, episode, explore=True):
        if explore and not self.ready(episode) and not self.cfg.get('continuation',{}).get('actor_during_replay_refill',False):
            exploration = self.cfg['exploration']
            if exploration.get('warmup') == 'balanced_episode_constant_grid':
                grid = exploration['warmup_episode_actions'][self.kind]
                if 1 <= episode <= len(grid):
                    value = float(grid[episode-1])
                    if not self.lo <= value <= self.hi:
                        raise ValueError('Warmup action outside controller bounds')
                    return value
            return float(self.explore.integers(20,201)) if self.kind=='B' else float(self.explore.uniform(self.lo,self.hi))
        with torch.no_grad():
            value=self.actor(torch.from_numpy(self.state(observation)).reshape(1,9)).item()
        if explore:
            e=self.cfg['exploration']
            frac=np.clip((episode-e['decay_episode_start'])/(e['decay_episode_end']-e['decay_episode_start']),0,1)
            start=e.get('sigma_start_each',{}).get(self.kind,e['sigma_start'])
            end=e.get('sigma_end_each',{}).get(self.kind,e['sigma_end'])
            sigma=start+frac*(end-start)
            self.z += -e['theta']*self.z+sigma*self.explore.normal()
            value=self.lo+(self.hi-self.lo)*float(np.clip((value-self.lo)/(self.hi-self.lo)+self.z,0,1))
        if not math.isfinite(value): raise ValueError('Non-finite Actor action')
        value=float(np.clip(value,self.lo,self.hi))
        return float(math.floor(value+.5)) if self.kind=='B' else value

    def add(self, rows):
        for row in rows:
            self.replay.add(self.state(row['observation']),row,self.state(row['next_observation']))

    def quota(self, episode, new):
        if not self.ready(episode):
            self.carry=0; return 0
        if self.replay.successful==0:
            raise RuntimeError(self.kind+' reached its replay threshold with no successful action interval; inspect evidence before changing the method')
        if not new: return 0
        l=self.cfg['learning']
        if self.kind=='B': return min(new,l['B_max_updates_per_episode'])
        count,self.carry=divmod(self.carry+new,l['K_new_transitions_per_update'])
        return min(count,l['K_max_updates_per_episode'])

    def _step(self, loss, network, optimizer):
        if not torch.isfinite(loss): raise RuntimeError('Non-finite DDPG loss')
        optimizer.zero_grad(set_to_none=True); loss.backward()
        for p in network.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all(): raise RuntimeError('Non-finite gradient')
        norm=nn.utils.clip_grad_norm_(network.parameters(),self.cfg['learning']['gradient_clip_global_norm'])
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in network.parameters()): raise RuntimeError('Non-finite parameter')
        return float(norm)

    def q(self,network,state,action,context=None):
        return network(state,action,context) if self.context_width else network(state,action)

    def blend_target(self,batch,next_q):
        target=batch['reward']+batch['discount']*(1-batch['done'])*next_q
        weight=self.cfg['learning'].get('critic_monte_carlo_weight',0.)
        if weight:target=(target+weight*batch['monte_carlo_return'])/(1+weight)
        return target

    def update(self, episode):
        l=self.cfg['learning']
        decay_end=l.get('per_beta_decay_episode_end',self.cfg['experiment']['training_episodes_max'])
        frac=np.clip((episode-129)/max(1,decay_end-129),0,1)
        beta=float(l['per_beta_start']+frac*(l['per_beta_end']-l['per_beta_start']))
        indices,batch,weights,info=self.replay.sample(l['batch_size'],beta)
        x={k:torch.from_numpy(v) for k,v in batch.items()}
        w=torch.from_numpy(weights)  # float64 self-normalized weights, sum=1
        with torch.no_grad():
            next_q=self.q(self.target_critic,x['next_state'],self.target_actor(x['next_state']),x.get('next_context'))
            target=self.blend_target(x,next_q)
        td=target-self.q(self.critic,x['state'],x['action'],x.get('context'))
        critic_loss=(w*td.square()).sum()
        decay_norm=math.sqrt(sum(float((l['critic_weight_decay']*p.detach()).square().sum())
                                  for p in self.critic.parameters() if p.ndim>1))
        cgrad=self._step(critic_loss,self.critic,self.critic_optimizer)
        self.critic.requires_grad_(False)
        try:
            before=[p.detach().clone() for p in self.actor.parameters()]
            with torch.no_grad(): old_action=self.actor(x['state']).clone()
            policy_action=self.actor(x['state'])
            actor_values=-self.q(self.critic,x['state'],policy_action,x.get('context'))
            anchor_penalty=torch.zeros_like(policy_action)
            if self.anchor_actor is not None:
                with torch.no_grad():reference=self.anchor_actor(x['state'])
                anchor_penalty=self.anchor_weight*((policy_action-reference)/(self.hi-self.lo)).square()
            actor_loss=(w*(actor_values+anchor_penalty)).sum()
            actor_frozen=self.updates < l.get('actor_warmup_updates_each',{}).get(self.kind,0)
            agrad=0. if actor_frozen else self._step(actor_loss,self.actor,self.actor_optimizer)
        finally:
            self.critic.requires_grad_(True)
        with torch.no_grad():
            pchange=math.sqrt(sum(float((p-old).square().sum()) for p,old in zip(self.actor.parameters(),before)))
            achange=float((self.actor(x['state'])-old_action).abs().mean())
            for online,target_net in ((self.actor,self.target_actor),(self.critic,self.target_critic)):
                for p,t in zip(online.parameters(),target_net.parameters()): t.lerp_(p,l['tau'])
        self.replay.update(indices,td.detach().numpy().reshape(-1)); self.updates+=1
        info.update(critic_loss=float(critic_loss),actor_loss=float(actor_loss),beta=beta,
                    critic_data_gradient_norm=cgrad,actor_gradient_norm=agrad,critic_decay_term_norm=decay_norm,
                    actor_parameter_change=pchange,actor_action_change=achange,update=self.updates,
                    target_mean=float(target.mean()),target_abs_max=float(target.abs().max()),
                    td_abs_mean=float(td.detach().abs().mean()),actor_frozen_for_critic_warmup=actor_frozen,
                    actor_anchor_penalty_mean=float(anchor_penalty.detach().mean()))
        return info

    def monitor(self):
        n=min(self.replay.size,self.cfg['monitoring']['uniform_replay_max_samples'])
        if not n: return {}
        idx=self.monitor_rng.choice(self.replay.size,n,replace=False)
        b={k:torch.from_numpy(v[idx]) for k,v in self.replay.data.items()}
        with torch.no_grad():
            action=self.actor(b['state']); target_action=self.target_actor(b['next_state'])
            q=self.q(self.critic,b['state'],b['action'],b.get('context'))
            policy_q=self.q(self.critic,b['state'],action,b.get('context'))
            next_q=self.q(self.target_critic,b['next_state'],target_action,b.get('next_context'))
            target=self.blend_target(b,next_q)
            logits=self.actor.head(self.actor.encoder(b['state']))
            tensors=(q,policy_q,next_q,target,action,logits)
            if any(not torch.isfinite(t).all() for t in tensors): raise RuntimeError('Non-finite uniform replay diagnostic')
            p99=max(float(torch.quantile(t.abs(),.99)) for t in (q,policy_q,next_q,target))
            normalized=(action-self.lo)/(self.hi-self.lo)
            sat=float(((normalized<=.01)|(normalized>=.99)).float().mean())
            # A finite, low-loss Critic can still be useless to DDPG if it has
            # become constant in its action input. Probe the whole action range,
            # not just a possibly optimal/saturated policy action.
            counterfactual=torch.stack([self.q(self.critic,b['state'],torch.full_like(action,value),b.get('context'))
                                        for value in (self.lo,(self.lo+self.hi)/2,self.hi)])
            action_span=float((counterfactual.max(0).values-counterfactual.min(0).values).max())
        variable=action.detach().requires_grad_(True)
        sensitivity=torch.autograd.grad(self.q(self.critic,b['state'],variable,b.get('context')).sum(),variable)[0]*(self.hi-self.lo)
        if not torch.isfinite(sensitivity).all(): raise RuntimeError('Non-finite Critic action sensitivity')
        gradient_max=float(sensitivity.abs().max())
        settings=self.cfg['monitoring']
        flat=(gradient_max<=settings.get('normalized_action_gradient_flat_below',1e-10) and
              action_span<=settings.get('counterfactual_Q_span_flat_below',1e-8))
        self.flat_action_checks=self.flat_action_checks+1 if flat else 0
        self.bad_checks=self.bad_checks+1 if p99>self.cfg['monitoring']['q_or_target_abs_p99_stop_above'] else 0
        if self.bad_checks>=self.cfg['monitoring']['consecutive_checks_to_stop']:
            raise RuntimeError(self.kind+' Q/target abs-P99 repeatedly exceeds 40')
        if self.flat_action_checks>=settings.get('consecutive_flat_action_checks_to_stop',3):
            raise RuntimeError('%s Critic lost action dependence for %d consecutive replay probes '
                               '(normalized dQ/da max=%g, counterfactual Q span=%g); '
                               'save diagnostics and repair before continuing.'%
                               (self.kind,self.flat_action_checks,gradient_max,action_span))
        return {'abs_Q_or_target_p99':p99,'pure_actor_saturation':sat,
                'logit_span_max':float((logits.max(1).values-logits.min(1).values).max()),
                'zero_reward_fraction':float((b['reward']==0).float().mean()),'bad_checks':self.bad_checks,
                'normalized_action_gradient_abs_max':gradient_max,'counterfactual_Q_span_max':action_span,
                'consecutive_flat_action_checks':self.flat_action_checks}

    def checkpoint(self):
        state={k:getattr(self,k).state_dict() for k in ('actor','critic','target_actor','target_critic','actor_optimizer','critic_optimizer')}
        if self.anchor_actor is not None:state['anchor_actor']=self.anchor_actor.state_dict()
        state.update(replay=self.replay.checkpoint(),updates=self.updates,carry=self.carry,bad_checks=self.bad_checks,
                     flat_action_checks=self.flat_action_checks,z=self.z,
                     explore=copy.deepcopy(self.explore.bit_generator.state),monitor_rng=copy.deepcopy(self.monitor_rng.bit_generator.state))
        return state

    def restore(self, state):
        for k in ('actor','critic','target_actor','target_critic','actor_optimizer','critic_optimizer'): getattr(self,k).load_state_dict(state[k])
        if self.anchor_actor is not None:self.anchor_actor.load_state_dict(state.get('anchor_actor',state['actor']))
        self.replay.restore(state['replay'])
        for k in ('updates','carry','bad_checks','z'): setattr(self,k,state[k])
        self.flat_action_checks=state.get('flat_action_checks',0)
        self.explore.bit_generator.state=state['explore']; self.monitor_rng.bit_generator.state=state['monitor_rng']
