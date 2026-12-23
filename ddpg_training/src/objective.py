"""Exact discounted event integration and independent B/K action intervals."""
import math
import copy


def n_step(rows, length):
    """Overlapping Bellman targets over real subsequent action intervals.

    This changes the Replay target, never the episode score or native events.
    A target stops at termination and bootstraps only from its actual endpoint.
    """
    if not isinstance(length,int) or length<1:
        raise ValueError('n-step horizon must be a positive integer')
    if length==1: return rows
    result=[]
    for index,row in enumerate(rows):
        reward=0.; discount_product=1.; elapsed=0.; successful=False
        for count,end in enumerate(rows[index:index+length],1):
            reward+=discount_product*end['reward']
            discount_product*=end['discount'];elapsed+=end['dt']
            successful |= end['successful_followup']
            if end['done']: break
        target=copy.deepcopy(row)
        target.update(reward=reward,discount=discount_product,dt=elapsed,done=end['done'],
            next_observation=end['next_observation'],successful_followup=successful,
            n_step_count=count)
        if 'next_critic_context' in end:target['next_critic_context']=end['next_critic_context']
        result.append(target)
    return result


def with_monte_carlo_returns(rows):
    """Actual discounted future reward after each executed action, no bootstrap."""
    result=copy.deepcopy(rows);value=0.
    for row in reversed(result):
        value=row['reward']+row['discount']*(0. if row['done'] else value)
        row['monte_carlo_return']=value
    return result


def critic_context(row,cfg):
    stats=row.get('statistics')
    if not isinstance(stats,list) or len(stats)!=5 or not math.isfinite(stats[0]) or stats[0]<0:
        raise ValueError('Missing real sample count for training Critic context')
    maximum=cfg['learning'].get('critic_q_normalization_max',100000)
    if maximum<=2:raise ValueError('Invalid Critic q normalization')
    return [max(0.,min(1.,1-row['time']/cfg['scene']['maxTime'])),
            max(0.,min(1.,math.log(max(2.,stats[0]))/math.log(maximum)))]


def discount(dt, cfg):
    if dt < 0 or not math.isfinite(dt):
        raise ValueError('Invalid elapsed time')
    return cfg['learning']['discount_per_budget'] ** (dt / cfg['learning']['discount_budget_seconds'])


def solutions(rows, cfg):
    H = cfg['reward']['budget_seconds']
    lower = cfg['reward']['distance_lower_bound']
    previous_time, previous_cost, previous_seq = 0.0, math.inf, -1
    kept = []
    for row in rows:
        t, c, seq = row['time'], row['cost'], row['seq']
        if not math.isfinite(t) or not math.isfinite(c) or t <= 0 or t < previous_time or seq <= previous_seq:
            raise ValueError('Invalid ordered solution event')
        if c < lower - 1e-12 * max(1, lower) or c > previous_cost + 1e-12 * max(1, c):
            raise ValueError('Invalid incumbent cost')
        c = max(c, lower)  # only accepted numerical noise at the proven bound
        if t <= H and c < previous_cost:
            kept.append(dict(row, cost=c))
        previous_time, previous_cost, previous_seq = t, c, seq
    return kept


def reward_interval(events, start, end, cfg, terminal=False):
    """Boundary keys (time, seq) resolve equal-clock-tick credit ownership."""
    H = cfg['reward']['budget_seconds']
    a, b = start[0], end[0]
    if not (0 <= a <= b <= H) or start > end or (terminal and b != H):
        raise ValueError('Invalid reward interval')
    r = cfg['reward']
    rate = -math.log(cfg['learning']['discount_per_budget']) / cfg['learning']['discount_budget_seconds']
    cuts = sorted({a, b, *(e['time'] for e in events if a < e['time'] < b)})
    value = 0.0
    for left, right in zip(cuts, cuts[1:]):
        cost = math.inf
        for event in events:
            if event['time'] <= left:
                cost = event['cost']
        q = r['distance_lower_bound']/cost
        utility = (r['solved_time_weight']*math.isfinite(cost) + r['quality_time_weight']*q)/H
        value += utility * discount(left-a, cfg) * -math.expm1(-rate*(right-left))/rate
    if events and start <= (events[0]['time'], events[0]['seq']) < end:
        value += r['success_impulse']*discount(events[0]['time']-a, cfg)
    if terminal:
        q = r['distance_lower_bound']/events[-1]['cost'] if events else None
        value += discount(H-a, cfg)*(r['terminal_quality_weight']*q if q is not None else r['failure_terminal'])
    if not math.isfinite(value) or abs(value) > r['absolute_remaining_return_bound'] + 1e-10:
        raise ValueError('Reward outside declared finite-horizon bound')
    return value


def score(rows, cfg):
    events = solutions(rows, cfg)
    return reward_interval(events, (0.0, -1), (cfg['reward']['budget_seconds'], math.inf), cfg, True)


def training_potential(time, cfg):
    """Discounted solved-time baseline; changes Q's offset, not action ordering."""
    method = cfg['learning'].get('reward_potential')
    if method is None:
        return 0.0
    if method != 'discounted_ideal_solved_time_v1':
        raise ValueError('Unknown training reward potential')
    H = cfg['scene']['maxTime']
    if not 0 <= time <= H:
        raise ValueError('Potential time outside the training horizon')
    rate = -math.log(cfg['learning']['discount_per_budget']) / cfg['learning']['discount_budget_seconds']
    remaining = H-time
    integral = remaining if rate == 0 else -math.expm1(-rate*remaining)/rate
    return cfg['reward']['solved_time_weight']*integral/H


def transitions(result, cfg):
    if not result['valid']:
        raise ValueError('Invalid path')
    H = cfg['reward']['budget_seconds']
    events = solutions(result['solutions'], cfg)
    all_rows = sorted(result['trace'] + result['solutions'], key=lambda e: e['seq'])
    for x, y in zip(all_rows, all_rows[1:]):
        if x['seq'] >= y['seq'] or x['time'] > y['time']:
            raise ValueError('Protocol event IDs/times are not strictly ordered')
    output = {'B': [], 'K': []}
    for kind in output:
        decisions = [e for e in result['trace'] if e['kind'] == kind]
        if len(decisions) != result[kind+'_calls']:
            raise ValueError('Executed decision trace is incomplete')
        for i, row in enumerate(decisions):
            nxt = decisions[i+1] if i+1 < len(decisions) else None
            start = (row['time'], row['seq'])
            end = (nxt['time'], nxt['seq']) if nxt else (H, math.inf)
            if not (row['time'] < H):
                raise ValueError('Non-executed/late action entered replay')
            value = reward_interval(events, start, end, cfg, nxt is None)
            output[kind].append({
                'observation': row['observation'], 'action': row['action'], 'reward': value,
                'next_observation': nxt['observation'] if nxt else [0.0]*3,
                'done': nxt is None, 'dt': end[0]-start[0], 'discount': discount(end[0]-start[0], cfg),
                'seq': row['seq'], 'time': row['time'],
                'successful_followup': any(start <= (e['time'], e['seq']) < end for e in events)
                    or any((e['time'], e['seq']) < start for e in events),
            })
            if cfg['learning'].get('critic_context'):
                output[kind][-1].update(critic_context=critic_context(row,cfg),
                    next_critic_context=critic_context(nxt,cfg) if nxt else [0.,0.])
            if cfg['learning'].get('reward_potential'):
                transition = output[kind][-1]
                transition['unshaped_reward'] = value
                transition['reward'] += (transition['discount']*training_potential(end[0], cfg)
                                         - training_potential(start[0], cfg))
    return output
