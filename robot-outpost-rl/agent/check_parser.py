"""Check FrameParser against the simulator. Ground truth is used ONLY here (never in the agent)."""
import sys, time
import numpy as np
from env.gym_wrapper import RobotAlienGarden
from agent.frame_parser import FrameParser


def place(k, l, c): return 1 + (k - 1) * 25 + l * 5 + c


def behaviour(g, rng, eps):
    """Reactive heuristic + random actions to visit diverse states (analysis only)."""
    leg = g.legal()
    if rng.random() < eps:
        return int(rng.choice(np.flatnonzero(leg)))
    P = g.plants
    zl = [sum(1 for z in g.zombies if z[0] == l) for l in range(5)]
    shoot = [(P[l] == 2).sum() for l in range(5)]
    blk = [(P[l] == 3).sum() for l in range(5)]
    for l in range(5):
        if zl[l] and not shoot[l] and g.coins >= 5 and leg[place(2, l, 0)]: return place(2, l, 0)
    for l in range(5):
        if zl[l] and shoot[l] and not blk[l] and g.coins >= 2 and leg[place(3, l, 2)]: return place(3, l, 2)
    if (P == 1).sum() < 4 and g.coins >= 3:
        for c in (0, 1):
            for l in (2, 1, 3, 0, 4):
                if leg[place(1, l, c)] and not zl[l]: return place(1, l, c)
    return 0


def main(n_ep=60):
    env, parser = RobotAlienGarden(), FrameParser()
    rng = np.random.default_rng(0)
    n = 0
    bad = dict(coins=0, t=0, plants=0, mask=0, zcount=0, zhp=0, bar=0, zcell=0)
    tot = dict(zcell=0, zhp=0, bar=0)
    stacked = 0
    t0 = time.time()
    for ep in range(n_ep):
        obs, _ = env.reset(seed=1000 + ep)
        eps = [0.0, 0.1, 0.3][ep % 3]
        while True:
            g = env.game
            s, mask = parser(obs)
            n += 1
            bad["coins"] += s["coins"] != g.coins
            bad["t"] += s["t"] != g.t
            bad["plants"] += not np.array_equal(s["plants"], g.plants)
            bad["mask"] += not np.array_equal(mask, g.legal())
            zc = np.zeros((5, 7), int); zh = np.zeros((5, 7), int)
            for (l, pos, hp) in g.zombies:
                zc[l, pos - 1] += 1; zh[l, pos - 1] = max(zh[l, pos - 1], hp)
            bad["zcell"] += not np.array_equal(s["zcount"] > 0, zc > 0)
            bad["zcount"] += not np.array_equal(s["zcount"], zc)
            single = (zc == 1)
            tot["zhp"] += single.sum(); bad["zhp"] += (s["zhp"][single] != zh[single]).sum()
            stacked += (zc > 1).sum()
            # plant bars (only compared when no zombie in the cell)
            for l in range(5):
                for c in range(5):
                    if zc[l, c] == 0 and g.plants[l, c] in (1, 3):
                        want = 10 - g.age[l, c] if g.plants[l, c] == 1 else g.potato_hp[l, c]
                        tot["bar"] += 1; bad["bar"] += s["plant_bar"][l, c] != want
            obs, r, te, tr, _ = env.step(behaviour(g, rng, eps))
            if te or tr: break
    dt = time.time() - t0
    print(f"frames: {n}   parse+test time per frame: {1000*dt/n:.2f} ms")
    for k, v in bad.items():
        extra = f"/{tot[k]}" if k in tot else f"/{n}"
        print(f"  {k:7s} errors: {v}{extra}")
    print("  stacked-zombie cells seen:", stacked)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
