"""Versioned continuation runs with real-PDT development evaluation.

Completed historical runs are immutable parents. Each batch has an explicit
increment budget; reaching a budget is never treated as reaching the goal.
"""
import copy
from pathlib import Path
import random
import traceback
import numpy as np
import torch

from . import evaluation, native_evaluation, objective, runtime, tables
from .common import BASE, BUILD, ROOT, config, digest, identity, panels, read, run_json, sha, timing_lock, write
from .training import agents_from, load_checkpoint, process_episode, save_checkpoint, same_learning_result


def inherit(agents, cfg, parent):
    parent = Path(parent).resolve()
    pcfg = read(parent.parent.parent/'config.json')
    data = torch.load(parent, map_location='cpu', weights_only=False)
    if data['config_sha256'] != digest(pcfg) or data['phase'] != 'episode_complete':
        raise ValueError('Parent checkpoint/config identity mismatch')
    if cfg.get('continuation',{}).get('initialization')=='actors_only':
        for key in ('scene','features'):
            if cfg[key] != pcfg[key]: raise ValueError('Incompatible inherited Actor: '+key)
        network=copy.deepcopy(cfg['network'])
        # The Actor is unchanged when only the training Critic gains context.
        if cfg['learning'].get('critic_context'):
            network['critic_action_fusion']=pcfg['network']['critic_action_fusion']
        expanded=network['tsk_K'] != pcfg['network']['tsk_K']
        if expanded:
            if network['tsk_K'] != [1,8,15] or pcfg['network']['tsk_K'] != [3,9,15]:
                raise ValueError('Unimplemented inherited Actor action migration')
            network['tsk_K']=pcfg['network']['tsk_K']
        if network != pcfg['network']:raise ValueError('Incompatible inherited Actor architecture')
        if data['episode'] != cfg['continuation']['parent_episode']:
            raise ValueError('Parent episode differs from specification')
        projection={}
        for kind,agent in agents.items():
            agent.actor.load_state_dict(data['agents'][kind]['actor'])
            temperature=cfg['continuation'].get('actor_logit_temperature',1.)
            if not np.isfinite(temperature) or temperature<1:
                raise ValueError('Invalid inherited-Actor temperature')
            with torch.no_grad():
                agent.actor.head[-1].weight.div_(temperature)
                agent.actor.head[-1].bias.div_(temperature)
            if kind=='K' and expanded:
                states=torch.from_numpy(data['agents']['K']['replay']['data']['state'][:2048])
                with torch.no_grad():
                    desired=agent.actor(states).clone()
                    target=float(desired.mean());eps=1e-4
                    high=(target-1-eps*7)/14
                    probabilities=torch.tensor([1-eps-high,eps,high]).clamp_min(1e-6)
                    agent.actor.consequents.copy_(torch.tensor([1.,8.,15.]))
                    agent.actor.head[-1].weight.zero_()
                    agent.actor.head[-1].bias.copy_(probabilities.log())
                    error=float((agent.actor(states)-desired).abs().max())
                if error>.05:raise ValueError('Inherited physical K policy projection error exceeds .05')
                projection={'old_bounds':[3,15],'new_bounds':[1,15],
                    'max_error_vs_tempered_parent':error,'initial_physical_K':target,
                    'preserved':'encoder and hidden weights','reset':'output projection for nonsaturated physical warm start'}
            agent.target_actor.load_state_dict(agent.actor.state_dict())
            if agent.anchor_actor is not None:agent.anchor_actor.load_state_dict(agent.actor.state_dict())
        model=parent.parent.parent/'exports'/(parent.stem+'.bin')
        if read(str(model)+'.json')['table_sha256'] != sha(model):
            raise ValueError('Inherited Actor table hash changed')
        return {'checkpoint':str(parent),'checkpoint_sha256':sha(parent),'episode':data['episode'],
            'parent_model':str(model),'parent_model_sha256':sha(model),
            'inherited':['B_online_Actor','K_online_Actor','physical_action_and_observation_contract'],
            'reset':['Critics','Critic_targets','Actor_targets_synchronized_to_inherited_Actors',
                'all_optimizer_moments','Replay_and_priorities','update_and_carry_counters','random_streams'],
            'reason':'Reward, multi-step targets and measured runtime changed; old Q/Replay/timing are incompatible',
            'actor_logit_temperature':temperature,
            'K_projection':projection,
            'actor_collection':'Inherited actors plus versioned exploration while refilling Replay; no uniform restart'}
    # Full Replay/Q/optimizer continuation is legal only with identical
    # observations, physical actions, reward, discount and learning semantics.
    expanded = cfg['network']['tsk_K'] != pcfg['network']['tsk_K']
    if expanded and (pcfg['network']['tsk_K'] != [3,9,15] or cfg['network']['tsk_K'] != [1,8,15]):
        raise ValueError('Unimplemented action migration')
    for key in ('scene','features','reward','exploration','decision_schedule'):
        if cfg[key] != pcfg[key]:
            raise ValueError('Full-state continuation incompatible: '+key)
    planner=copy.deepcopy(cfg['planner'])
    planner['initialBatchSize']=pcfg['planner']['initialBatchSize']
    if planner != pcfg['planner']:
        raise ValueError('Incompatible planner transition semantics')
    network=copy.deepcopy(cfg['network'])
    if expanded: network['tsk_K']=pcfg['network']['tsk_K']
    if network != pcfg['network']:
        raise ValueError('Incompatible network architecture')
    learning = copy.deepcopy(cfg['learning'])
    learning.pop('per_beta_decay_episode_end', None)
    if learning != pcfg['learning']:
        raise ValueError('Full-state continuation learning semantics changed')
    if cfg['learning']['per_beta_decay_episode_end'] != pcfg['experiment']['training_episodes_max']:
        raise ValueError('PER annealing continuation changed')
    if data['episode'] != cfg['continuation']['parent_episode']:
        raise ValueError('Parent episode differs from specification')
    for k, agent in agents.items():
        agent.restore(data['agents'][k])
    adaptation = expand_K(agents['K'],pcfg['network']['tsk_K'],cfg['network']['tsk_K']) if expanded else None
    torch.set_rng_state(data['torch_rng'])
    np.random.set_state(data['numpy_rng'])
    random.setstate(data['python_rng'])
    model=parent.parent.parent/'exports'/(parent.stem+'.bin')
    if model.exists() and read(str(model)+'.json')['table_sha256'] != sha(model):
        raise ValueError('Parent deployment model hash changed')
    return {'checkpoint':str(parent), 'checkpoint_sha256':sha(parent),
        'parent_model':str(model), 'parent_model_sha256':sha(model) if model.exists() else None,
        'parent_config_sha256':digest(pcfg), 'episode':data['episode'],
        'inherited':['actors','critics','targets','optimizers','replay_and_priorities',
                     'exploration_replay_monitor_RNG','OU','carry','updates','global_RNG'],
        'reset':['K_actor_final_projection','K_actor_and_critic_optimizer_moments'] if expanded else [],
        'initial_distribution_change':{'initialBatchSize_before':pcfg['planner']['initialBatchSize'],
            'initialBatchSize_after':cfg['planner']['initialBatchSize'],
            'reason':'Initial sampling count changes the initial distribution; physical control transitions, observations and rewards retain their meaning'},
        'adaptation':adaptation,
        'training_seeds':'new independent stream; parent learning schedule continues'}


def expand_K(agent, old_consequents, new_consequents):
    """Keep useful features/Replay; preserve Q under physical-action rescaling.

    The saturated output projection must be refitted when the TSK range changes.
    Its targets are the parent's physical actions, never benchmark labels.
    """
    rng=np.random.default_rng(6173821)
    count=min(2048,agent.replay.size)
    states=torch.from_numpy(agent.replay.data['state'][rng.choice(agent.replay.size,count,replace=False)])
    actions=torch.linspace(float(old_consequents[0]),float(old_consequents[-1]),count).reshape(-1,1)
    old_lo,old_hi=float(old_consequents[0]),float(old_consequents[-1])
    new_lo,new_hi=float(new_consequents[0]),float(new_consequents[-1])
    errors={}
    for name in ('critic','target_critic'):
        net=getattr(agent,name)
        # restore() loaded weights into the new constructor; calculate the
        # original outputs with the original normalization before remapping.
        net.low,net.high=old_lo,old_hi
        with torch.no_grad():
            desired=net(states,actions).clone()
            layer=net.head[0]
            old_weight=layer.weight[:,-1].clone()
            layer.weight[:,-1].mul_((new_hi-new_lo)/(old_hi-old_lo))
            layer.bias.add_(old_weight*((new_lo-old_lo)/(old_hi-old_lo)))
        net.low,net.high=new_lo,new_hi
        with torch.no_grad(): errors[name+'_max_physical_Q_error']=float((net(states,actions)-desired).abs().max())
    for name in ('actor','target_actor'):
        net=getattr(agent,name)
        with torch.no_grad():
            desired=net(states).clone()
            net.consequents.copy_(torch.tensor(new_consequents,dtype=torch.float32))
            target=float(desired.mean())
            eps=1e-4
            high=(target-new_lo-eps*(new_consequents[1]-new_lo))/(new_hi-new_lo)
            p=torch.tensor([1-eps-high,eps,high]).clamp_min(1e-6)
            net.head[-1].weight.zero_(); net.head[-1].bias.copy_(p.log())
        net.head[-1].requires_grad_(True)
        optimizer=torch.optim.Adam(net.head[-1].parameters(),lr=.001)
        for _ in range(128):
            optimizer.zero_grad(set_to_none=True)
            loss=(net(states)-desired).square().mean()
            loss.backward(); optimizer.step()
        with torch.no_grad(): errors[name+'_max_physical_action_error']=float((net(states)-desired).abs().max())
        if name=='target_actor': net.requires_grad_(False)
    agent.actor_optimizer.state.clear(); agent.critic_optimizer.state.clear()
    errors.update(old_K_bounds=[old_lo,old_hi],new_K_bounds=[new_lo,new_hi],
        physical_replay_retained=True,critic_normalization='exact affine first-layer reparameterization',
        projection='inherited features; output projection fitted to parent actions on 2048 Replay states')
    if max(errors['critic_max_physical_Q_error'],errors['target_critic_max_physical_Q_error'])>1e-5:
        raise RuntimeError('Critic normalization migration did not preserve physical Q')
    if errors['actor_max_physical_action_error']>.05 or errors['target_actor_max_physical_action_error']>.05:
        raise RuntimeError('TSK projection migration failed to preserve parent actions')
    return errors


def curve_review(metrics, cfg):
    """Explicit numerical guard; visual acceptance remains the user's decision."""
    flit = metrics['FLIT']
    n = len(flit['runs'])
    checks = {}
    for key in ('FIT','EIT'):
        base = metrics[key]
        samples = []
        for t in (.02,.04,.08,.15,.3,.6):
            values = []
            for group in (flit, base):
                costs = [next((c for et,c in reversed(r['events']) if et <= t), float('inf'))
                         for r in group['runs']]
                values.append(float(np.sort(costs)[len(costs)//2]))
            samples.append({'time':t, 'FLIT':native_evaluation.finite(values[0]),
                            key:native_evaluation.finite(values[1])})
        checks[key] = {'cost_samples':samples,
            'terminal_no_regression':flit['final_cost_median'] is not None and
                (base['final_cost_median'] is None or flit['final_cost_median'] <= base['final_cost_median']*1.01),
            'initial_no_regression':flit['initial_cost_median'] is not None and
                (base['initial_cost_median'] is None or flit['initial_cost_median'] <= base['initial_cost_median']),
            'success_no_clear_regression':flit['successes'] >= base['successes']-max(1,int(.01*n)),
            'early_middle_no_regression':all(s[key] is None or
                (s['FLIT'] is not None and s['FLIT'] <= s[key]*1.01) for s in samples[1:-1])}
    passed = all(v['status'] == 'point_estimate_target_met' for v in metrics['comparison'].values())
    passed &= flit['successes']/n >= .98
    passed &= all(v[k] for v in checks.values() for k in ('terminal_no_regression',
        'initial_no_regression','success_no_clear_regression','early_middle_no_regression'))
    return {'quantitative_and_cost_guards_pass':bool(passed), 'checks':checks,
            'visual_acceptance':'not_claimed; user runs final display benchmark'}


def train(config_path, run_path, resume=False):
    run = Path(run_path).resolve()
    cfg = config(config_path)
    ready=read(BASE/'review/optimization_20261114/readiness.json')
    if (not ready.get('passed') or ready['identity'] != identity() or
            ready['specification_sha256'] != sha(config_path)):
        raise RuntimeError('Continuation validation identity changed; rerun readiness checks')
    with timing_lock():
        if resume:
            if (run/'complete.json').exists():
                raise RuntimeError('Sealed optimization run; create a new child run')
            if read(run/'manifest.json')['identity'] != identity():
                raise RuntimeError('Optimization source/runtime identity changed')
            cfg=read(run/'config.json'); seeds=read(run/'seeds.json')
            frozen=read(run/'benchmark_snapshot.json'); calibration=read(run/'calibration.json')
            agents=agents_from(cfg,seeds)
            start=load_checkpoint(sorted((run/'checkpoints').glob('ep*.pt'))[-1],agents,cfg,seeds)
        else:
            run.mkdir(parents=True, exist_ok=False)
            seeds=panels(cfg)
            agents=agents_from(cfg,seeds)
            origin=inherit(agents,cfg,ROOT/cfg['continuation']['parent_checkpoint'])
            start=origin['episode']
            frozen=evaluation.freeze_benchmark(cfg)
            write(run/'native_context.json', frozen['source'])
            parent=ROOT/'ddpg_training/runs/pa8_ddpg_v3_5/exports/ep000256.bin'
            calibration=run_json([BUILD/'paper_training_worker','--calibrate',parent])
            from .preflight import hardware
            calibration.update(hardware=hardware(),worker_sha256=sha(BUILD/'paper_training_worker'),
                model_sha256=sha(parent))
            cfg['timing']['calibration'].update({k:calibration[k] for k in ('B_lookup_seconds','K_lookup_seconds')})
            write(run/'config.json',cfg); write(run/'seeds.json',seeds)
            write(run/'benchmark_snapshot.json',frozen); write(run/'calibration.json',calibration)
            write(run/'origin.json',origin)
            write(run/'manifest.json',{'identity':identity(),'specification_sha256':sha(config_path),
                'native_binary_sha256':sha(native_evaluation.NATIVE),'parent':origin,
                'increment_budget':cfg['continuation']['increment_episodes'],
                'development_root':cfg['continuation']['development_root'],
                'test_root':cfg['continuation']['test_root'], 'final_report':'user will run benchmark'})
            save_checkpoint(run/'checkpoints'/('ep%06d.pt'%start),start,agents,cfg,seeds)
        try:
            maximum=cfg['experiment']['training_episodes_max']
            for ep in range(start+1,maximum+1):
                path=run/'episodes'/('ep%06d.json'%ep)
                if path.exists():
                    saved=read(path); result=saved['result']
                    for k,a in agents.items():
                        a.explore.bit_generator.state=saved['exploration_after'][k]['rng']
                        a.z=saved['exploration_after'][k]['z']
                else:
                    result=runtime.episode(cfg,seeds['training'][ep-1],agents,ep,calibration,
                        run/'stderr'/('ep%06d.log'%ep),run/'native_context.json')
                    write(path,{'result':result,'exploration_after':{
                        k:{'rng':a.explore.bit_generator.state,'z':a.z} for k,a in agents.items()}})
                diagnostics=process_episode(agents,result,ep,cfg)
                path=run/'learning'/('ep%06d.json'%ep)
                if path.exists():
                    if not same_learning_result(read(path),diagnostics):
                        raise RuntimeError('Committed optimization gradients do not replay exactly')
                else: write(path,diagnostics)
                if ep % 8 == 0:
                    print('Continuation ep%d/%d J=%.5f updates B/K=%d/%d' %
                        (ep,maximum,diagnostics['J'],agents['B'].updates,agents['K'].updates),flush=True)
                if ep % cfg['experiment']['checkpoint_and_eval_every'] == 0 or ep == maximum:
                    checkpoint=run/'checkpoints'/('ep%06d.pt'%ep)
                    save_checkpoint(checkpoint,ep,agents,cfg,seeds)
                    table=run/'exports'/('ep%06d.bin'%ep)
                    if not table.exists(): tables.export(table,agents,cfg,ep)
                    if not Path(str(table)+'.json').exists():
                        tables.metadata(table,cfg,'trained_checkpoint',{'episode':ep,
                            'recovered_complete_atomic_export':True})
                    uniform=tables.validate(table,agents,cfg)
                    observations=[d['observation'] for d in result['trace']]
                    collected=tables.validate(table,agents,cfg,observations)
                    write(run/'exports'/('ep%06d.validation.json'%ep),
                        {'uniform':uniform,'recent_training':collected})
                    metrics=native_evaluation.evaluate(cfg,frozen,table,run/'development'/('ep%06d'%ep),
                        cfg['continuation']['development_root'],cfg['experiment']['development_seeds'])
                    review=curve_review(metrics,cfg)
                    write(run/'development'/('ep%06d.curves.json'%ep),review)
                    candidate={'episode':ep,'table':str(table),'checkpoint':str(checkpoint),
                        'metrics':metrics['FLIT'],'comparisons':metrics['comparison'],'curve_review':review}
                    write(run/'candidates'/('ep%06d.json'%ep),candidate)
                    if review['quantitative_and_cost_guards_pass']:
                        write(run/'selected.json',candidate)
                        test=native_evaluation.evaluate(cfg,frozen,table,run/'independent_test',
                            cfg['continuation']['test_root'],cfg['experiment']['independent_test_seeds'])
                        write(run/'complete.json',{'reason':'development_target_met_candidate_locked',
                            'selected':{'episode':ep,'table':str(table),'checkpoint':str(checkpoint)},
                            'development_comparison':metrics['comparison'],
                            'independent_test_comparison':test['comparison'],
                            'independent_test_curves':curve_review(test,cfg),
                            'final_display_benchmark':'user will run; visual acceptance pending'})
                        return run
                    if cfg['continuation'].get('review_each_checkpoint',False):
                        write(run/'review_required.json',{'episode':ep,'goal_met':False,
                            'comparison':metrics['comparison'],'reason':'checkpoint review before next bounded batch'},replace=True)
                        return run
            write(run/'batch_complete.json',{'reason':'increment_budget_exhausted_not_goal_achieved',
                'last_episode':maximum,'next':'inspect diagnostics before allocating next batch'})
        except BaseException as error:
            write(run/'interruption.json',{'error':str(error),'traceback':traceback.format_exc()},replace=True)
            raise
    return run
