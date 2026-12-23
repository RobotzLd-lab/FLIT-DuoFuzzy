"""Differentiable, bounded zero-order TSK actor with 27 explicit product rules."""
import itertools
import numpy as np
import torch
from torch import nn

RULES = list(itertools.product(range(3), repeat=3))


class RuleActor(nn.Module):
    def __init__(self, low, high):
        super().__init__()
        self.low, self.high = float(low), float(high)
        self.register_buffer('indices', torch.tensor(RULES, dtype=torch.long))
        # Disjoint center intervals preserve low < medium < high semantics.
        self.register_buffer('center_lower', torch.tensor([0., .35, .70]))
        self.raw_centers = nn.Parameter(torch.tensor([[-.693147, 0., .693147]] * 3))
        self.raw_widths = nn.Parameter(torch.full((3, 3), -.733969))  # sigma=.20
        self.raw_consequents = nn.Parameter(torch.randn(27) * .35)

    def parameters_physical(self):
        centers = self.center_lower + .30 * self.raw_centers.sigmoid()
        widths = .08 + .37 * self.raw_widths.sigmoid()
        consequents = self.low + (self.high-self.low) * self.raw_consequents.sigmoid()
        return centers, widths, consequents

    def explain(self, obs):
        centers, widths, consequents = self.parameters_physical()
        log_mu = -.5 * ((obs[..., :, None]-centers)/widths).square()
        log_w = sum(log_mu[..., j, self.indices[:, j]] for j in range(3))
        weights = log_w.softmax(-1)
        return (weights * consequents).sum(-1, keepdim=True), weights, consequents

    def forward(self, obs):
        return self.explain(obs)[0]

    def export(self):
        centers, widths, consequents = self.parameters_physical()
        return dict(centers=centers.detach().tolist(), sigmas=widths.detach().tolist(),
                    consequents=consequents.detach().tolist(), bounds=[self.low,self.high])


def evaluate_numpy(model, observations, explain=False):
    x = np.asarray(observations, dtype=np.float64)
    centers, widths = np.asarray(model['centers']), np.asarray(model['sigmas'])
    log_mu = -.5*((x[..., :, None]-centers)/widths)**2
    idx = np.asarray(RULES)
    logits = sum(log_mu[...,j,idx[:,j]] for j in range(3))
    weights = np.exp(logits-logits.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    value = (weights*np.asarray(model['consequents'])).sum(axis=-1)
    return (value,weights) if explain else value


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6,128),nn.LeakyReLU(.01),
            nn.Linear(128,128),nn.LeakyReLU(.01),nn.Linear(128,64),nn.LeakyReLU(.01),nn.Linear(64,1))

    def forward(self, observation, normalized_action, context):
        return self.net(torch.cat((observation,normalized_action,context),dim=-1))
