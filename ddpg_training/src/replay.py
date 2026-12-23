"""FIFO proportional PER with sum/min/max trees and an isolated RNG."""
import copy
import numpy as np


class Replay:
    def __init__(self, capacity, seed, alpha=.6, epsilon=1e-6, context_width=0, monte_carlo=False):
        self.capacity, self.alpha, self.epsilon = capacity, alpha, epsilon
        self.base = 1 << (capacity-1).bit_length()
        self.sum = np.zeros(2*self.base, dtype=np.float64)
        self.minimum = np.full(2*self.base, np.inf, dtype=np.float64)
        self.maximum = np.zeros(2*self.base, dtype=np.float64)
        self.data = {name: np.empty((capacity, width), dtype=np.float32)
                     for name, width in [('state',9),('action',1),('reward',1),('next_state',9),
                                         ('done',1),('discount',1),('dt',1)]}
        if context_width:
            self.data.update(context=np.empty((capacity,context_width),dtype=np.float32),
                             next_context=np.empty((capacity,context_width),dtype=np.float32))
        if monte_carlo:self.data['monte_carlo_return']=np.empty((capacity,1),dtype=np.float32)
        self.position = self.size = self.successful = 0
        self.rng = np.random.default_rng(seed)

    def _set(self, index, priority):
        if not np.isfinite(priority) or priority <= 0:
            raise ValueError('Invalid PER priority')
        priority = float(priority)
        node = self.base+index
        value = priority**self.alpha
        self.sum[node] = self.minimum[node] = value
        self.maximum[node] = priority
        while node > 1:
            node //= 2
            self.sum[node] = self.sum[2*node] + self.sum[2*node+1]
            self.minimum[node] = min(self.minimum[2*node], self.minimum[2*node+1])
            self.maximum[node] = max(self.maximum[2*node], self.maximum[2*node+1])
        if not np.isfinite(self.sum[1]):
            raise ValueError('Non-finite PER mass')

    def add(self, state, row, next_state):
        values = dict(state=state, action=row['action'], reward=row['reward'], next_state=next_state,
                      done=float(row['done']), discount=row['discount'], dt=row['dt'])
        if 'context' in self.data:
            values.update(context=row['critic_context'],next_context=row['next_critic_context'])
        if 'monte_carlo_return' in self.data:values['monte_carlo_return']=row['monte_carlo_return']
        if any(not np.isfinite(v).all() for v in map(np.asarray, values.values())):
            raise ValueError('Non-finite transition')
        if row['dt'] < 0 or not 0 < row['discount'] <= 1 or type(row['done']) is not bool:
            raise ValueError('Invalid terminal/discount transition')
        for key, value in values.items():
            self.data[key][self.position] = value
        self._set(self.position, self.maximum[1] if self.size else 1.0)
        self.position = (self.position+1) % self.capacity
        self.size = min(self.size+1, self.capacity)
        self.successful += bool(row.get('successful_followup', False))

    def sample(self, count, beta):
        if not self.size or not 0 <= beta <= 1:
            raise ValueError('Invalid PER sample')
        masses = (np.arange(count)+self.rng.random(count))*self.sum[1]/count
        indices = np.ones(count, dtype=np.int64)
        for _ in range(self.base.bit_length()-1):
            indices *= 2
            right = masses >= self.sum[indices]
            masses -= np.where(right, self.sum[indices], 0)
            indices += right
        indices -= self.base
        p = self.sum[self.base+indices]/self.sum[1]
        if np.any(indices >= self.size) or np.any(p <= 0) or not np.isfinite(p).all():
            raise ValueError('PER sampled an inactive or invalid leaf')
        logw = -beta*(np.log(self.size)+np.log(p))
        relative = np.exp(logw-logw.max())
        weights = relative/relative.sum(dtype=np.float64)
        if not np.isfinite(weights).all() or weights.sum() <= 0:
            raise ValueError('Invalid self-normalized IS weights')
        info = {'IS_raw_quantiles': np.quantile(np.exp(logw), [0,.5,.99,1]).tolist(),
                'IS_normalized_quantiles': np.quantile(weights, [0,.5,.99,1]).tolist(),
                'IS_effective_sample_size': float(1/np.square(weights).sum()),
                'pool_min_probability': float(self.minimum[1]/self.sum[1])}
        return indices, {key: array[indices] for key, array in self.data.items()}, weights[:,None], info

    def update(self, indices, errors):
        priorities = {}
        for i, error in zip(indices, errors):
            if not 0 <= int(i) < self.size or not np.isfinite(error):
                raise ValueError('Invalid PER error/index')
            priorities[int(i)] = max(priorities.get(int(i), 0), abs(float(error))+self.epsilon)
        for i, value in priorities.items():
            self._set(i, value)

    def checkpoint(self):
        return {'capacity':self.capacity,'alpha':self.alpha,'epsilon':self.epsilon,
                'position':self.position,'size':self.size,'successful':self.successful,
                'priorities':self.maximum[self.base:self.base+self.size].copy(),
                'data':{k:v[:self.size].copy() for k,v in self.data.items()},
                'rng':copy.deepcopy(self.rng.bit_generator.state)}

    def restore(self, state):
        if (state['capacity'],state['alpha'],state['epsilon']) != (self.capacity,self.alpha,self.epsilon):
            raise ValueError('Replay specification mismatch')
        if set(state['data'])!=set(self.data):raise ValueError('Replay observation/target schema mismatch')
        self.sum.fill(0); self.minimum.fill(np.inf); self.maximum.fill(0)
        self.position,self.size,self.successful = state['position'],state['size'],state['successful']
        for k,v in state['data'].items(): self.data[k][:self.size]=v
        for i,p in enumerate(state['priorities']): self._set(i,p)
        self.rng.bit_generator.state=state['rng']
