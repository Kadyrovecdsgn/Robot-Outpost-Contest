"""CV parser: raw RGB frame (3,80,160) uint8 -> structured state + legal-action mask.

Works ONLY from pixels and static templates (agent/templates.npz). No simulator state.
"""
from pathlib import Path
import numpy as np

COST = (0, 3, 5, 2)           # kind 1 sunflower, 2 shooter, 3 blocker (read from the README rules)
ZCFG = [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]
ZCFG_N = np.array([len(c) for c in ZCFG])
SPR_H, CELL_W = 12, 16


def _pink(d):
    """Pink-bar signal of a diff-from-background row d (3,W) -> (W,) in [0,~1.2]."""
    dr, dg, db = d[0], d[1], d[2]
    return np.where(dr > 60, np.clip((db - dg) / 74.0, 0, 1.3), 0.0)


class FrameParser:
    def __init__(self, path=None):
        z = np.load(path or Path(__file__).with_name("templates.npz"))
        self.ref = z["ref"].astype(np.int16)
        self.tbar = z["tbar"].astype(np.int16)                       # (101,3,3,100)
        self.sprite = z["sprite"].astype(np.int16)                   # (5,7,7,4,3,12,16)
        self.sunbar = z["sunbar"].astype(np.int16)                   # (5,5,10,3,16)
        self.potbar = z["potbar"].astype(np.int16)                   # (5,5,4,3,16)
        zb = z["zbar"].astype(np.int16)                              # (5,7,3,8,3,20)
        self.zpink = np.stack([_pink(zb.reshape(-1, 3, zb.shape[-1])[i]) for i in range(zb.shape[0]*zb.shape[1]*zb.shape[2]*zb.shape[3])]
                              ).reshape(zb.shape[0], zb.shape[1], zb.shape[2], zb.shape[3], zb.shape[-1])  # (5,7,3,8,20)
        # pink mass table [idx, hp] (mean over lane/col)
        self.zmass = np.zeros((3, 8))
        for idx in range(3):
            for hp in range(1, 8):
                self.zmass[idx, hp] = np.mean([_pink(zb[l, c, idx, hp]).sum() for l in range(5) for c in (1, 3, 5)])
        self.zmass_hp = self.zmass[:, 1:].mean(0)                     # (7,) indexed hp-1
        self.coin_xy = [(3, int(round((8 + k * 11 + 3.5) / 2))) for k in range(5)]
        self.cost = np.array(COST)
        # lookup for mask construction
        self._cells = np.arange(25)

    # ------------------------------------------------------------------ parsing
    def parse(self, obs):
        f = obs.astype(np.int16)
        coins = 0
        for y, x in self.coin_xy:
            px = f[:, y, x]
            coins += int(px[0] > 200 and px[1] > 180 and px[2] < 170)
        t = int(np.abs(self.tbar - f[:, 2:5, 60:160]).sum(axis=(1, 2, 3)).argmin())

        # --- zombies: pink bars in row 20+14*lane
        zpresent = np.zeros((5, 7), bool)
        zmass = np.zeros((5, 7))
        for l in range(5):
            r = 20 + 14 * l
            p = _pink(f[:, r, :] - self.ref[:, r, :])
            on = p > 0.3
            if not on.any():
                continue
            xs = np.flatnonzero(on)
            start = 0
            for i in range(1, len(xs) + 1):
                if i == len(xs) or xs[i] != xs[i - 1] + 1:     # end of a segment
                    seg = xs[start:i]
                    col = (seg[0] - 23) // 18
                    if 0 <= col <= 6 and len(seg) >= 1:
                        zpresent[l, col] = True
                        zmass[l, col] += p[seg[0]:seg[-1] + 2].sum()
                    start = i

        # --- cells: plant type (+ zombie configuration) by sprite-region template match
        plants = np.zeros((5, 5), np.int8)
        zcount = np.zeros((5, 7), np.int8)
        zhp = np.zeros((5, 7), np.int8)
        plant_bar = np.full((5, 5), -1, np.int8)     # sunflower: remaining life 1..10 ; blocker: hp 1..3 ; else -1
        for l in range(5):
            y0 = 8 + 14 * l
            for c in range(7):
                x0 = 24 + 18 * c
                d = f[:, y0:y0 + SPR_H, x0:x0 + CELL_W] - self.ref[:, y0:y0 + SPR_H, x0:x0 + CELL_W]
                tpl = self.sprite[l, c]
                cfgs = range(1, 7) if zpresent[l, c] else (0,)
                kinds = range(4) if c < 5 else (0,)
                best = (1 << 60, 0, 0)
                for ci in cfgs:
                    for k in kinds:
                        e = np.abs(d - tpl[ci, k]).sum()
                        if e < best[0]:
                            best = (e, ci, k)
                _, ci, k = best
                if c < 5:
                    plants[l, c] = k
                if zpresent[l, c]:
                    zcount[l, c] = ZCFG_N[ci]
                    r = 20 + 14 * l
                    pk = _pink(f[:, r, x0:x0 + CELL_W + 4] - self.ref[:, r, x0:x0 + CELL_W + 4])
                    idxs = (ci - 1,) if ci <= 3 else tuple(ZCFG[ci])      # which list-indices sit in this cell
                    errs = np.abs(self.zpink[l, c][list(idxs)][:, 1:] - pk).sum(-1)   # (n_idx, 7)
                    if ci <= 3:
                        zhp[l, c] = int(errs[0].argmin()) + 1
                    else:                                                  # stacked: bars overlap -> report union hp
                        zhp[l, c] = int(errs.min(0).argmin()) + 1
                if c < 5 and k in (1, 3) and not zpresent[l, c]:
                    r = 20 + 14 * l
                    row = f[:, r, x0:x0 + CELL_W] - self.ref[:, r, x0:x0 + CELL_W]
                    if k == 1:
                        a = np.abs(self.sunbar[l, c] - row).sum(axis=(1, 2)).argmin()
                        plant_bar[l, c] = 10 - a
                    else:
                        h = np.abs(self.potbar[l, c, 1:] - row).sum(axis=(1, 2)).argmin() + 1
                        plant_bar[l, c] = h
        return dict(coins=coins, t=t, plants=plants, plant_bar=plant_bar,
                    zcount=zcount, zhp=zhp)

    # ------------------------------------------------------------------ mask
    def legal_mask(self, s):
        """Reproduces the rules in the README (cost vs coins, empty cell, last robot cannot be removed)."""
        mask = np.zeros(101, bool)
        mask[0] = True
        empty = (s["plants"].ravel() == 0)
        for kind in (1, 2, 3):
            if s["coins"] >= COST[kind]:
                mask[1 + (kind - 1) * 25: 1 + kind * 25] = empty
        if np.count_nonzero(s["plants"]) > 1:
            mask[76:] = ~empty
        return mask

    def __call__(self, obs):
        s = self.parse(obs)
        return s, self.legal_mask(s)
