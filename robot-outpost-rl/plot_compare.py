"""Plot mean ± std over seeds for baseline vs our run and print the competition metrics.

  python plot_compare.py --baseline runs/baseline --ours runs/ours --seeds 1 2 3
Each run dir must contain s<seed>/training.csv (columns: steps, validation_mean_survival, ...).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_csv(path):
    """Tolerant reader: skips the header, NUL bytes and a half-written last line (file may still be growing)."""
    text = Path(path).read_text(errors="ignore").replace("\x00", "")
    lines = text.splitlines()
    if text and not text.endswith(("\n", "\r")):
        lines = lines[:-1]
    rows = []
    for line in lines[1:]:
        parts = line.strip().split(",")
        if len(parts) >= 3:
            try:
                rows.append([float(x) for x in parts[:3]])
            except ValueError:
                pass
    return np.array(rows).reshape(-1, 3)


def load(root, seeds):
    runs = [read_csv(Path(root) / f"s{s}" / "training.csv") for s in seeds]
    n = min(len(r) for r in runs)
    if n == 0:
        raise SystemExit(f"{root}: no finished evaluations yet in at least one seed")
    if any(len(r) != n for r in runs):
        print(f"WARNING {root}: seeds have {[len(r) for r in runs]} checkpoints (unfinished runs?) -> using the first {n}")
    runs = [r[:n] for r in runs]
    return runs[0][:, 0], np.stack([r[:, 1] for r in runs])          # (seeds, checkpoints)


def metrics(name, steps, v):
    m = v.mean(0)
    i = int(m.argmax())
    print(f"{name:14s} peak of seed-mean curve: {m[i]:6.2f} (at {int(steps[i]):6d})   "
          f"mean over checkpoints: {m.mean():6.2f}   final: {m[-1]:6.2f}   "
          f"per-seed final: {np.round(v[:, -1], 1).tolist()}")
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="runs/baseline")
    ap.add_argument("--ours", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--ours-seeds", type=int, nargs="+", default=None, help="defaults to --seeds")
    ap.add_argument("--ours-label", default="ours")
    ap.add_argument("--out", default="comparison_seeds123.png")
    a = ap.parse_args()

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    steps, base = load(a.baseline, a.seeds)
    bm = metrics("Nature CNN", steps, base)
    ax.plot(steps, bm, color="#3453a0", label=f"DQN · Nature CNN (seeds {a.seeds})")
    ax.fill_between(steps, bm - base.std(0, ddof=1), bm + base.std(0, ddof=1), color="#3453a0", alpha=0.2)
    ax.axhline(bm.max(), color="#3453a0", ls=":", lw=1, label=f"baseline peak {bm.max():.1f}")
    if a.ours:
        oseeds = a.ours_seeds or a.seeds
        steps2, ours = load(a.ours, oseeds)
        om = metrics(a.ours_label, steps2, ours)
        ax.plot(steps2, om, color="#d1495b", label=f"{a.ours_label} (seeds {oseeds})")
        ax.fill_between(steps2, om - ours.std(0, ddof=1), om + ours.std(0, ddof=1), color="#d1495b", alpha=0.2)
        above = (om > bm.max()).sum()
        print(f"checkpoints above baseline peak: {above}/{len(om)}")
    ax.set(xlabel="Training environment steps", ylabel="Mean evaluation return", ylim=(0, 100))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(a.out, dpi=160)
    print("saved", a.out)
