"""PA2 v2: calibrated explicit fuzzy-DDPG, independent recorded experiment."""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

BASE = Path(__file__).resolve().parents[1]
ROOT = next(parent for parent in BASE.parents
            if (parent/'ompl/pdt').is_dir() and (parent/'ddpg_training').is_dir())
sys.path[:0] = [str(BASE.parent), str(ROOT)]
from training.probe import config, context_file
from training.train import write, sha
from training.src.rules import Critic, evaluate_numpy
from training.v2.rules import RuleActor, RULES, calibrate
from training.v2 import objective
from ddpg_training.src import runtime

runtime.BUILD = BASE/'build'
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def make_config(scene="PA2", run=None):
    cfg = config(width=.03, offset=.18, initial=20, horizon=1.5)
    calibration = {}
    probes = sorted((BASE/'v2/probes').glob('[0-9]*_[0-9]*.json'))
    for kind in ('B', 'K'):
        observations = [e['observation'] for p in probes for e in json.loads(p.read_text())['trace']
                        if e['kind'] == kind]
        calibration[kind] = calibrate(observations)
    cfg.update(version='pa2_interpretable_fuzzy_ddpg_v2', seed=2026111702,
        actor=dict(type='calibrated_zero_order_TSK', rule_count=27,
                   inputs=['global_invalid_ratio', 'branch_local_invalid_ratio', 'raw_informed_measure'],
                   calibration=calibration, observation_definition='unchanged_flit_observation_v1'),
        reward=dict(budget_seconds=1.5, distance_lower_bound=.70, success_impulse=3.,
                    quality_gain_weight=2., running_cost_weight=.05,
                    solved_time_weight=0., quality_time_weight=0., terminal_quality_weight=1.,
                    failure_terminal=-3., absolute_remaining_return_bound=10.),
        learning=dict(discount_per_budget=.97, discount_budget_seconds=1.5,
                      critic_context=['remaining_fraction', 'log_q_fraction'],
                      critic_q_normalization_max=100000, critic_lr=.001,
                      actor_lr=.0006, membership_lr=.0001, batch_size=128,
                      warmup_episodes=64, critic_warmup_updates=64, tau=.005,
                      replay='balanced_pre_post_solution_cross_local_zero_nonzero'),
        experiment=dict(episodes=768, pilot_episodes=128, checkpoint_every=64,
                        development_seeds=list(range(95000, 95008)),
                        independent_seeds=list(range(96000, 96024)),
                        training_seed_start=200000, preferred_demo_seed=81240,
                        selection='valid_success_then_demo_gate_then_response_with_quality_floor',
                        quality_floor_fraction=.97, min_development_successes=7,
                        demo_targets=dict(median_B_calls=6, median_B_p90_p10=40.,
                                          median_same_q_psi_p90_p10=.8),
                        no_variation_reward=True, external_algorithm_comparisons=False),
        timing=dict(training='active_native_time_excludes_python_and_IPC',
                    inference='direct_Cpp_normalized_product_TSK',
                    display='continuous_iteration_playback_no_value_holds'))
    if scene != 'PA2':
        prepared = json.loads((run/'scene.json').read_text())
        if prepared['scene'] != scene:
            raise RuntimeError('Scene selection differs from frozen run')
        index = ['PC2','PD2','PB2'].index(scene)+1
        cfg.update(prepared['base_config'])
        cfg['version'] = scene.lower().replace('d','')+'_interpretable_fuzzy_ddpg_v2'
        cfg['seed'] += index*100
        cfg['actor']['calibration'] = prepared['calibration']
        H = cfg['scene']['maxTime']
        cfg['reward'].update(budget_seconds=H,
            distance_lower_bound=math.dist(cfg['scene']['start'],cfg['scene']['goal']))
        cfg['learning']['discount_budget_seconds'] = H
        cfg['experiment'].update(development_seeds=list(range(95000+index*1000,95008+index*1000)),
            independent_seeds=list(range(96000+index*1000,96024+index*1000)),
            training_seed_start=200000+index*10000, preferred_demo_seed=95000+index*1000,
            demo_seed_candidates=list(range(95000+index*1000,95008+index*1000)),
            fixed_demo_min_B_span=30, visual_review_frames=2400)
        cfg['geometry_sha256'] = sha(run/'deployment_context.json')
    return cfg


class Agent:
    def __init__(self, kind, cfg, seed):
        self.kind, self.cfg = kind, cfg
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.lo, self.hi = (20., 200.) if kind == 'B' else (1., 6.)
        self.actor = RuleActor(self.lo, self.hi, cfg['actor']['calibration'][kind])
        if cfg.get('profile') == 'performance-v3':
            prior = cfg['learning']['initial_action_prior'][kind]
            fraction = np.clip((prior-self.lo)/(self.hi-self.lo),.01,.99)
            spread = cfg['learning'].get('initial_consequent_logit_spread',.75)
            with torch.no_grad():
                self.actor.raw_consequents.copy_(torch.tensor(math.log(fraction/(1-fraction)))+
                    torch.empty(27).uniform_(-spread,spread))
        self.critic = Critic()
        self.target_actor = copy.deepcopy(self.actor).requires_grad_(False)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam([
            dict(params=[self.actor.raw_consequents], lr=cfg['learning'].get('actor_lr_by_branch',{}).get(kind,cfg['learning']['actor_lr'])),
            dict(params=[self.actor.raw_centers, self.actor.raw_widths],
                 lr=cfg['learning'].get('membership_lr_by_branch',{}).get(kind,cfg['learning']['membership_lr']))])
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=cfg['learning']['critic_lr'])
        self.memory = []; self.updates = 0; self.actor_updates = 0
        self.refresh()

    def refresh(self):
        self.inference = self.actor.export()

    def action(self, observation, episode, explore=True):
        warmup = self.cfg['learning']['warmup_episodes']
        if explore and episode <= warmup:
            value = self.rng.uniform(self.lo, self.hi)
        else:
            value = float(evaluate_numpy(self.inference, observation))
            if explore:
                fraction = np.clip((episode-warmup)/(self.cfg['experiment']['episodes']-warmup), 0, 1)
                sigma = (.12*(1-fraction)+.025*fraction)*(self.hi-self.lo)
                value += self.rng.normal(0, sigma)
        value = float(np.clip(value, self.lo, self.hi))
        return float(math.floor(value+.5)) if self.kind == 'B' else value

    def update(self, rows, episode):
        rows = objective.n_step(objective.with_monte_carlo_returns(rows), 8 if self.kind == 'K' else 1)
        self.memory.extend(rows)
        if len(self.memory) > 200000:
            self.memory = self.memory[-200000:]
        if episode <= 64 or len(self.memory) < 128 or not rows:
            return {}
        # Balance real state strata independently for each controller.
        groups = [[r for r in self.memory if r['stratum'] == j] for j in range(4)]
        groups = [g for g in groups if g]
        losses = []
        for _ in range(24):
            batch = [groups[j % len(groups)][self.rng.integers(len(groups[j % len(groups)]))]
                     for j in range(128)]
            def tensor(key):
                return torch.tensor(np.asarray([r[key] for r in batch]), dtype=torch.float32)
            obs, nxt = tensor('observation'), tensor('next_observation')
            ctx, nctx = tensor('critic_context'), tensor('next_critic_context')
            action = (tensor('action')[:, None]-self.lo)/(self.hi-self.lo)
            rew, disc, done = tensor('reward')[:, None], tensor('discount')[:, None], tensor('done')[:, None]
            mc = tensor('monte_carlo_return')[:, None]
            with torch.no_grad():
                na = (self.target_actor(nxt)-self.lo)/(self.hi-self.lo)
                target = rew+disc*(1-done)*self.target_critic(nxt, na, nctx)
            pred = self.critic(obs, action, ctx)
            loss = nn.functional.smooth_l1_loss(pred, target)+.5*nn.functional.smooth_l1_loss(pred, mc)
            self.critic_optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), 5.)
            self.critic_optimizer.step(); self.updates += 1
            if self.updates > 64:
                self.critic.requires_grad_(False)
                actor_loss = -self.critic(obs, (self.actor(obs)-self.lo)/(self.hi-self.lo), ctx).mean()
                self.actor_optimizer.zero_grad(); actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 5.)
                self.actor_optimizer.step(); self.critic.requires_grad_(True)
                self.actor_updates += 1
            with torch.no_grad():
                for online, target_net in ((self.actor, self.target_actor), (self.critic, self.target_critic)):
                    for p, t in zip(online.parameters(), target_net.parameters()):
                        t.lerp_(p, .005)
            if not torch.isfinite(loss) or any(not torch.isfinite(p).all() for p in self.actor.parameters()):
                raise RuntimeError('Nonfinite training value')
            losses.append(float(loss))
        self.refresh()
        return dict(critic_loss_mean=float(np.mean(losses)), critic_updates=self.updates,
                    actor_updates=self.actor_updates, replay_size=len(self.memory))


def export(run, episode, agents, cfg):
    path = run/'exports'/('ep%06d.model' % episode)
    write(path, dict(format='flit_explicit_tsk_v2', rule_order=RULES,
                     controllers={k: a.actor.export() for k, a in agents.items()}))
    write(str(path)+'.json', dict(kind='flit_explicit_fuzzy_ddpg_v2',
        inference_contract='fuzzy_rules_ddpg_v2', version=cfg['version'], episode=episode,
        observation_version='flit_observation_v1',
        scene={k:v for k,v in cfg['scene'].items() if k in ('objective','goalType','dimensions','boundarySideLengths','collisionCheckResolution')}, planner=cfg['planner'],
        table_sha256=sha(path), action_bounds={'B': [20, 200], 'K': [1, 6]},
        B_round='floor(value+0.5)', inputs=cfg['actor']['inputs'],
        inference='direct_normalized_product_TSK_no_tensor_interpolation',
        training_config_sha256=sha(run/'config.json'),
        training_constants=dict(B_n_step=1, K_n_step=8, updates_per_episode=24,
            replay_capacity=200000, batch_size=128, critic_mc_auxiliary_weight=.5,
            gradient_norm_clip=5., exploration_sigma_fraction_start=.12,
            exploration_sigma_fraction_end=.025),
        geometry_sha256=cfg.get('geometry_sha256'),
        training_source_sha256=sha(Path(__file__))))
    return path


def summary(result, cfg):
    sol = [s for s in result['solutions'] if s['time'] <= cfg['scene']['maxTime']]
    observations = {k: [e for e in result['trace'] if e['kind'] == k] for k in ('B', 'K')}
    ranges = {}; winners = {}; same_q = {}
    for k, events in observations.items():
        values = np.array([e['action'] for e in events])
        ranges[k] = dict(min=float(values.min()), max=float(values.max()),
                         p90_p10=float(np.quantile(values, .9)-np.quantile(values, .1))) if len(values) else dict(min=0, max=0, p90_p10=0)
    for e in observations['K']:
        same_q.setdefault(e['statistics'][0], []).append(e)
    spans = []
    for events in same_q.values():
        if len(events) >= 10 and len({e['observation'][1] for e in events}) >= 3:
            a = [e['action'] for e in events]
            spans.append(float(np.quantile(a, .9)-np.quantile(a, .1)))
    report = dict(seed=result['seed'], success=bool(sol), valid=result['valid'],
                first_time=sol[0]['time'] if sol else None,
                final_cost=sol[-1]['cost'] if sol else None,
                quality=cfg['reward']['distance_lower_bound']/sol[-1]['cost'] if sol else 0., J=objective.score(sol, cfg),
                B_calls=result['B_calls'], K_calls=result['K_calls'],
                B=ranges['B'], psi=ranges['K'],
                same_q_psi_p90_p10=float(np.median(spans)) if spans else 0.)
    if cfg.get('profile') == 'performance-v3':
        ref = cfg['reward']['reference_cost']
        report.update(first_cost=sol[0]['cost'] if sol else None,
            time_to_target={str(e):next((s['time'] for s in sol if s['cost']<=ref*(1+e)),None)
                            for e in [.02,.05,.10]},
            cost_at={str(t):next((s['cost'] for s in reversed(sol) if s['time']<=t),None)
                     for t in [.05,.1,.2,.4]})
    return report


def evaluate(run, ep, agents, cfg, ctx, seeds, panel):
    directory = run/panel/('ep%06d' % ep); directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in seeds:
        result = runtime.episode(cfg, seed, agents, ep, calibration,
                                 directory/('%s.log' % seed), ctx, False)
        write(directory/('%s.json' % seed), result); rows.append(summary(result, cfg))
    report = dict(episode=ep, runs=rows, successes=sum(r['success'] for r in rows),
                  mean_quality=float(np.mean([r['quality'] for r in rows])),
                  mean_J=float(np.mean([r['J'] for r in rows])),
                  median_B_calls=float(np.median([r['B_calls'] for r in rows])),
                  median_B_p90_p10=float(np.median([r['B']['p90_p10'] for r in rows])),
                  median_same_q_psi_p90_p10=float(np.median([r['same_q_psi_p90_p10'] for r in rows])))
    report['demo_gate'] = all(report[k] >= v for k, v in cfg['experiment']['demo_targets'].items())
    report['response_score'] = (min(report['median_B_p90_p10']/40, 2)+
                                min(report['median_same_q_psi_p90_p10']/.8, 2)+
                                .5*min(report['median_B_calls']/6, 2))
    if cfg.get('profile') == 'performance-v3':
        report.update(median_first_time=float(np.median([r['first_time'] if r['success'] else cfg['scene']['maxTime'] for r in rows])),
            median_first_cost=float(np.median([r['first_cost'] if r['success'] else 2. for r in rows])),
            target_hits={str(e):sum(r['time_to_target'][str(e)] is not None for r in rows) for e in [.02,.05,.10]})
    write(directory/'summary.json', report)
    print('EVAL', json.dumps({k: v for k, v in report.items() if k != 'runs'}), flush=True)
    return report


def checkpoint(run, ep, agents, cfg):
    value = dict(episode=ep, config_sha256=sha(run/'config.json'), torch_rng=torch.get_rng_state(), agents={})
    for k, a in agents.items():
        value['agents'][k] = {name: getattr(a, name).state_dict() for name in
            ('actor', 'critic', 'target_actor', 'target_critic', 'actor_optimizer', 'critic_optimizer')}
        value['agents'][k].update(memory=a.memory, updates=a.updates, actor_updates=a.actor_updates,
                                 rng=a.rng.bit_generator.state)
    path = run/'checkpoints'/('ep%06d.pt' % ep); path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix('.tmp'); torch.save(value, temporary); temporary.replace(path)


def select(run, cfg, candidates):
    eligible = []
    for c in candidates:
        if c['episode'] == 0:
            continue
        state = torch.load(run/'checkpoints'/('ep%06d.pt' % c['episode']), weights_only=False)
        if all(state['agents'][k]['actor_updates'] > 0 for k in ('B', 'K')):
            eligible.append(c)
    valid = [c for c in eligible if c['successes'] >= cfg['experiment']['min_development_successes'] and all(r['valid'] for r in c['runs'])]
    if not valid:
        raise RuntimeError('No trained checkpoint passes minimum planning success')
    floor = max(c['mean_quality'] for c in valid)*cfg['experiment']['quality_floor_fraction']
    valid = [c for c in valid if c['mean_quality'] >= floor]
    winner = max(valid, key=(lambda c: (c['mean_J'],c['mean_quality'],c['response_score']))
                 if cfg.get('profile') == 'performance-v3' else
                 (lambda c: (c['demo_gate'], c['response_score'], c['mean_quality'])))
    write(run/'selection.json', dict(selected=winner, candidates=candidates,
        rule=cfg['experiment']['selection'], quality_floor=floor,
        independent_seeds_not_used_for_selection=True))
    return winner


def main():
    global calibration
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='pa2_rules_v2')
    parser.add_argument('--scene', choices=['PA2','PC2','PD2','PB2'], default='PA2')
    parser.add_argument('--stop-after', type=int, default=768)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--profile', choices=['visual-v2','performance-v3'], default='visual-v2')
    args = parser.parse_args()
    run = BASE/'runs'/args.run; run.mkdir(parents=True, exist_ok=True)
    cfg = (json.loads((run/'prepared_config.json').read_text()) if args.profile == 'performance-v3'
           else make_config(args.scene, run))
    prepared_contexts = {'profileB2D': 'ProfileB',
                         'profileA2D': 'ProfileA',
                         'profileD2D': 'ProfileD'}
    if args.profile == 'performance-v3' and (cfg.get('profile') != args.profile or
            cfg['scene'].get('type') != prepared_contexts.get(cfg['scene']['name']) or
            cfg['scene']['name'] not in prepared_contexts):
        raise RuntimeError('Prepared performance experiment mismatch')
    if (run/'config.json').exists():
        if json.loads((run/'config.json').read_text()) != cfg or not args.resume:
            raise RuntimeError('Existing immutable run; resume matching config or use a new run')
    else:
        write(run/'config.json', cfg)
    ctx = context_file(cfg, run/'native_context.json')
    agents = {k: Agent(k, cfg, cfg['seed']+i) for i, k in enumerate(('B', 'K'))}
    start = 0; candidates = []
    if not args.resume:
        export(run, 0, agents, cfg); checkpoint(run, 0, agents, cfg)
    import subprocess
    if (run/'calibration.json').exists():
        calibration = json.loads((run/'calibration.json').read_text())
    else:
        proc = subprocess.run([str(BASE/'build/pa2_worker'), '--calibrate', str(run/'exports/ep000000.model')],
                              capture_output=True, text=True, check=True)
        calibration = json.loads(proc.stdout); write(run/'calibration.json', calibration)
    if args.resume:
        data = torch.load(sorted((run/'checkpoints').glob('ep*.pt'))[-1], weights_only=False)
        if data['config_sha256'] != sha(run/'config.json'):
            raise RuntimeError('Resume configuration mismatch')
        for k, a in agents.items():
            state = data['agents'][k]
            for name in ('actor', 'critic', 'target_actor', 'target_critic', 'actor_optimizer', 'critic_optimizer'):
                getattr(a, name).load_state_dict(state[name])
            for name in ('memory', 'updates', 'actor_updates'):
                setattr(a, name, state[name])
            a.rng.bit_generator.state = state['rng']; a.refresh()
        torch.set_rng_state(data['torch_rng']); start = data['episode']
        candidates = [json.loads(p.read_text()) for p in sorted((run/'development').glob('ep*/summary.json'))]
    else:
        candidates.append(evaluate(run, 0, agents, cfg, ctx, cfg['experiment']['development_seeds'], 'development'))
    for ep in range(start+1, min(args.stop_after, cfg['experiment']['episodes'])+1):
        begun = time.monotonic()
        result = runtime.episode(cfg, cfg['experiment']['training_seed_start']+ep, agents, ep, calibration,
                                 run/'logs'/('ep%06d.log' % ep), ctx, True)
        rows = objective.transitions(result, cfg)
        learning = {k: a.update(rows[k], ep) for k, a in agents.items()}
        report = summary(result, cfg)
        write(run/'episodes'/('ep%06d.json' % ep), dict(result=result, summary=report, learning=learning))
        write(run/'progress.json', dict(episode=ep, total=cfg['experiment']['episodes'], summary=report,
            updates={k: dict(critic=a.updates, actor=a.actor_updates) for k, a in agents.items()}))
        if ep % 8 == 0:
            print('TRAIN', ep, json.dumps(report), 'wall', round(time.monotonic()-begun, 2), flush=True)
        if ep % 64 == 0 or ep == args.stop_after:
            checkpoint(run, ep, agents, cfg); export(run, ep, agents, cfg)
            candidates.append(evaluate(run, ep, agents, cfg, ctx, cfg['experiment']['development_seeds'], 'development'))
    winner = select(run, cfg, candidates)
    write(run/('pilot_review.json' if args.stop_after < 768 else 'training_complete.json'),
          dict(episodes=args.stop_after, selected_episode=winner['episode'], selected=winner,
               status='pilot_requires_review' if args.stop_after < 768 else 'trained_pending_native_validation'))


calibration = None
if __name__ == '__main__':
    main()
