"""Build static reference templates for FrameParser.

Run once:  python -m agent.make_templates
Templates are rendered from the public game assets (same as a texture atlas); the
agent never touches the simulator state at run time - it only loads agent/templates.npz.
"""
import numpy as np
from pathlib import Path
from env.gym_wrapper import RobotAlienGarden

# zombie index configurations inside one cell: tuple of in-lane list indices (mod 3 matters)
ZCFG = [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]
SPR_H, CELL_W = 12, 16           # sprite region (rows) and cell width (cols) in final pixels


def cell_xy(l, c):
    return 8 + 14 * l, 24 + 18 * c


def main():
    env = RobotAlienGarden()

    def render(plants=(), zombies=(), t=0, coins=0, age=0, hp=None):
        env.reset(seed=0)
        g = env.game
        g.plants[:] = 0
        g.zombies = [list(z) for z in zombies]
        g.coins, g.t = coins, t
        for (l, c, k) in plants:
            g.plants[l, c] = k
            g.potato_hp[l, c] = (hp if hp is not None else 3) if k == 3 else 1
            g.age[l, c] = age
        return env._observation().astype(np.int16)

    ref = render()
    tbar = np.stack([render(t=t)[:, 2:5, 60:160] for t in range(101)])      # (101,3,3,100)

    sprite = np.zeros((5, 7, len(ZCFG), 4, 3, SPR_H, CELL_W), np.int16)      # [l,c,cfg,kind,3,h,w]
    for l in range(5):
        for c in range(7):
            y0, x0 = cell_xy(l, c)
            for ci, cfg in enumerate(ZCFG):
                zs = []
                if cfg:
                    for i in range(max(cfg) + 1):                     # placeholders at col 6 keep idx order
                        zs.append([l, c + 1, 7] if i in cfg else [l, 7, 7])
                for k in range(4 if c < 5 else 1):
                    f = render(plants=[(l, c, k)] if k else (), zombies=zs)
                    sprite[l, c, ci, k] = (f - ref)[:, y0:y0 + SPR_H, x0:x0 + CELL_W]

    # bar rows (row 20+14*l), plant bars: sunflower remaining-life (age 0..9), potato hp 1..3
    sunbar = np.zeros((5, 5, 10, 3, CELL_W), np.int16)
    potbar = np.zeros((5, 5, 4, 3, CELL_W), np.int16)
    for l in range(5):
        r = 20 + 14 * l
        for c in range(5):
            _, x0 = cell_xy(l, c)
            for a in range(10):
                sunbar[l, c, a] = (render(plants=[(l, c, 1)], age=a) - ref)[:, r, x0:x0 + CELL_W]
            for h in range(1, 4):
                potbar[l, c, h] = (render(plants=[(l, c, 3)], hp=h) - ref)[:, r, x0:x0 + CELL_W]

    # zombie bar calibration: signed pink mass (R-G signal) of bar row, per (col 0..6, idx 0..2, hp 1..7)
    zbar = np.zeros((5, 7, 3, 8, 3, CELL_W + 4), np.int16)
    for l in range(5):
        r = 20 + 14 * l
        for c in range(7):
            x0 = 24 + 18 * c
            for idx in range(3):
                for hp in range(1, 8):
                    zs = [[l, 7, 7] for _ in range(idx)] + [[l, c + 1, hp]]
                    zbar[l, c, idx, hp] = (render(zombies=zs) - ref)[:, r, x0:x0 + CELL_W + 4]

    out = Path(__file__).with_name("templates.npz")
    np.savez_compressed(out, ref=ref.astype(np.uint8), tbar=tbar, sprite=sprite,
                        sunbar=sunbar, potbar=potbar, zbar=zbar)
    print("saved", out, out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
