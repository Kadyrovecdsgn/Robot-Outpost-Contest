"""Q-networks and feature helpers shared by training and evaluation."""
import numpy as np
import torch
from torch import nn

N_ACTIONS = 101
N_FEATS = 4


def make_feats(s):
    """Scalars read from the frame by FrameParser (clock/coins/wave phase)."""
    t = s["t"]
    return np.array([t / 100.0, s["coins"] / 5.0, t % 2, (t % 15) / 15.0], np.float32)


class _Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.b = nn.Sequential(nn.ReLU(), nn.Conv2d(c, c, 3, padding=1), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.b(x)


def _impala_trunk(chs=(16, 32, 32)):
    layers, c_in = [], 3
    for c in chs:
        layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.MaxPool2d(3, 2, 1), _Res(c), _Res(c)]
        c_in = c
    return nn.Sequential(*layers, nn.ReLU(), nn.Flatten())          # 80x160 -> 10x20x32 = 6400


def _nature_trunk():
    return nn.Sequential(nn.Conv2d(3, 32, 8, stride=4), nn.ReLU(), nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
                         nn.Conv2d(64, 64, 3), nn.ReLU(), nn.Flatten())   # 80x160 -> 6x16x64 = 6144


class QNet(nn.Module):
    """CNN trunk on the raw RGB frame + parsed scalars -> (dueling) Q over 101 actions, legal-action aware."""

    def __init__(self, arch="nature", dueling=True, hidden=512):
        super().__init__()
        self.trunk = _nature_trunk() if arch == "nature" else _impala_trunk()
        d = 6144 if arch == "nature" else 6400
        self.fc = nn.Sequential(nn.Linear(d + N_FEATS, hidden), nn.ReLU())
        self.dueling = dueling
        self.adv = nn.Linear(hidden, N_ACTIONS)
        self.val = nn.Linear(hidden, 1) if dueling else None

    def forward(self, obs, feats, mask=None):
        x = self.trunk(obs.float() / 255.0)
        h = self.fc(torch.cat([x, feats], dim=1))
        a = self.adv(h)
        if not self.dueling:
            return a
        if mask is None:
            m = a.mean(1, keepdim=True)
        else:
            mf = mask.float()
            m = (a * mf).sum(1, keepdim=True) / mf.sum(1, keepdim=True)
        return self.val(h) + a - m


def masked_argmax(q, mask):
    return q.masked_fill(~mask, float("-inf")).argmax(1)
