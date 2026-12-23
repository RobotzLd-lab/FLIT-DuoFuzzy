"""Outcome reward: first solution, genuine quality gain, small running cost."""
import math
from ddpg_training.src import objective as original

discount = original.discount
solutions = original.solutions
critic_context = original.critic_context
with_monte_carlo_returns = original.with_monte_carlo_returns
n_step = original.n_step


def reward_interval(events, start, end, cfg, terminal=False):
    if cfg['reward'].get('version') in ('early_quality_v3', 'first_solution_v4'):
        return early_quality_interval(events, start, end, cfg, terminal)
    a, b = start[0], end[0]
    H, r = cfg['scene']['maxTime'], cfg['reward']
    assert 0 <= a <= b <= H and start <= end
    value = 0.
    previous_quality = 0.
    for index, e in enumerate(events):
        quality = r['distance_lower_bound']/e['cost']
        if start <= (e['time'], e['seq']) < end:
            value += discount(e['time']-a, cfg)*(
                (r['success_impulse'] if index == 0 else 0.) +
                r['quality_gain_weight']*(quality-previous_quality))
        previous_quality = quality
    rate = -math.log(cfg['learning']['discount_per_budget'])/H
    integral = -math.expm1(-rate*(b-a))/rate if rate else b-a
    value -= r['running_cost_weight']*integral/H
    if terminal:
        value += discount(H-a, cfg)*(r['terminal_quality_weight']*previous_quality
                                    if events else r['failure_terminal'])
    if not math.isfinite(value) or abs(value) > 10:
        raise ValueError('Invalid bounded v2 reward')
    return value


def early_quality_interval(events, start, end, cfg, terminal=False):
    """True quality events and discounted occupancy, additive across B/K intervals."""
    a, b = start[0], end[0]
    H, r = cfg['scene']['maxTime'], cfg['reward']
    if not 0 <= a <= b <= H or start > end:
        raise ValueError('Invalid v3 credit interval')
    rate = -math.log(cfg['learning']['discount_per_budget']) / cfg['learning']['discount_budget_seconds']
    utility = lambda c: math.exp(-r['quality_sharpness']*max(0., c/r['reference_cost']-1.))
    value, previous = 0., 0.
    reached = set()
    for index, event in enumerate(events):
        u = utility(event['cost'])
        impulse = r['quality_gain_weight']*(u-previous)
        if index == 0:
            impulse += r['success_impulse']
            # A joint first-solution score favors both early registration and
            # high quality. No constant bonus for an early poor first path.
            impulse += r.get('first_solution_quality_weight', 0.)*u
        for threshold in r['quality_targets']:
            if threshold not in reached and event['cost'] <= r['reference_cost']*(1+threshold):
                impulse += r['target_impulse']
                reached.add(threshold)
        if start <= (event['time'], event['seq']) < end:
            value += discount(event['time']-a, cfg)*impulse
        previous = u
    cuts = sorted({a,b,*(e['time'] for e in events if a < e['time'] < b)})
    for left,right in zip(cuts,cuts[1:]):
        cost = next((e['cost'] for e in reversed(events) if e['time'] <= left),None)
        u = utility(cost) if cost is not None else 0.
        integral = -math.expm1(-rate*(right-left))/rate
        value += discount(left-a,cfg)*integral*(r['quality_time_weight']*u/
                  cfg['learning']['discount_budget_seconds']-r['running_cost_weight']/H)
    if terminal:
        value += discount(H-a,cfg)*(r['terminal_quality_weight']*previous if events else r['failure_terminal'])
    if not math.isfinite(value) or abs(value) > r['absolute_remaining_return_bound']:
        raise ValueError('Unbounded v3 reward')
    return value


def score(rows, cfg):
    return reward_interval(solutions(rows, cfg), (0., -1),
                           (cfg['scene']['maxTime'], math.inf), cfg, True)


def transitions(result, cfg):
    # Reuse strict protocol/sequence checks, replacing only interval rewards.
    output = original.transitions(result, cfg)
    events = solutions(result['solutions'], cfg)
    first = events[0]['time'] if events else math.inf
    for kind, rows in output.items():
        for i, row in enumerate(rows):
            end = (rows[i+1]['time'], rows[i+1]['seq']) if i+1 < len(rows) else (
                cfg['scene']['maxTime'], math.inf)
            row['reward'] = reward_interval(events, (row['time'], row['seq']), end,
                                             cfg, i+1 == len(rows))
            # Replay stratification; no stage label is an Actor input.
            row['stratum'] = 2*int(row['time'] >= first)+int(row['observation'][1] > 0)
    return output
