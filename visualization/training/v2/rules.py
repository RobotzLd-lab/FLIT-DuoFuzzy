"""Calibrated, ordered 27-rule TSK actors; observations retain their units."""
import itertools
import numpy as np
import torch
from torch import nn

RULES = list(itertools.product(range(3), repeat=3))


def calibrate(observations):
    x = np.asarray(observations, dtype=float)
    anchors, limits, widths = [], [], []
    for axis in range(3):
        values = x[:, axis]
        if axis == 1 and np.mean(values == 0) > .2 and np.any(values > 0):
            positive = values[values > 0]
            c = np.array([0., np.quantile(positive, .35), np.quantile(positive, .90)])
        else:
            c = np.quantile(values, [.05, .50, .95])
        # Separate coincident quantiles without replacing any actual observation.
        c = np.clip(c, .001, .999)
        for j in range(1, 3):
            c[j] = max(c[j], c[j-1]+.025)
        if c[-1] > .999:
            c -= c[-1]-.999
        c = np.maximum(c, .001)
        edges = np.array([max(0., c[0]-(c[1]-c[0])*.65),
                          (c[0]+c[1])*.5, (c[1]+c[2])*.5,
                          min(1., c[2]+(c[2]-c[1])*.65)])
        axis_limits = [[edges[j]+(1e-4 if j else 0),
                        edges[j+1]-(1e-4 if j < 2 else 0)] for j in range(3)]
        spacing = np.array([c[1]-c[0], min(np.diff(c)), c[2]-c[1]])
        anchors.append(c.tolist()); limits.append(axis_limits)
        widths.append(np.clip(.55*spacing, .008, .30).tolist())
    return dict(anchors=anchors, center_limits=limits, initial_widths=widths,
                width_limits=[.005, .45], observations=len(x))


def logit(x):
    x = np.clip(x, 1e-5, 1-1e-5)
    return np.log(x/(1-x))


class RuleActor(nn.Module):
    def __init__(self, low, high, calibration):
        super().__init__()
        self.low, self.high = float(low), float(high)
        self.register_buffer('indices', torch.tensor(RULES, dtype=torch.long))
        limits = np.array(calibration['center_limits'])
        self.register_buffer('center_lower', torch.tensor(limits[..., 0], dtype=torch.float32))
        self.register_buffer('center_upper', torch.tensor(limits[..., 1], dtype=torch.float32))
        self.raw_centers = nn.Parameter(torch.tensor(logit(
            (np.array(calibration['anchors'])-limits[..., 0]) /
            (limits[..., 1]-limits[..., 0])), dtype=torch.float32))
        self.raw_widths = nn.Parameter(torch.tensor(logit(
            (np.array(calibration['initial_widths'])-.005)/.445), dtype=torch.float32))
        # Broad initial rule consequents, not a prescribed state/action mapping.
        self.raw_consequents = nn.Parameter(torch.empty(27).uniform_(-2., 2.))

    def parameters_physical(self):
        centers = self.center_lower+(self.center_upper-self.center_lower)*self.raw_centers.sigmoid()
        widths = .005+.445*self.raw_widths.sigmoid()
        consequents = self.low+(self.high-self.low)*self.raw_consequents.sigmoid()
        return centers, widths, consequents

    def explain(self, obs):
        centers, widths, consequents = self.parameters_physical()
        log_mu = -.5*((obs[..., :, None]-centers)/widths).square()
        weights = sum(log_mu[..., j, self.indices[:, j]] for j in range(3)).softmax(-1)
        return (weights*consequents).sum(-1, keepdim=True), weights, consequents

    def forward(self, obs):
        return self.explain(obs)[0]

    def export(self):
        centers, widths, consequents = self.parameters_physical()
        limits = torch.stack((self.center_lower, self.center_upper), -1)
        return dict(centers=centers.detach().tolist(), sigmas=widths.detach().tolist(),
                    consequents=consequents.detach().tolist(), bounds=[self.low, self.high],
                    center_limits=limits.tolist(), width_limits=[.005, .45])
