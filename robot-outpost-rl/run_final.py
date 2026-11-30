"""FINAL run on the competition seeds: ONE run per seed (no cherry-picking), then 500-episode validation and the plot.

    python run_final.py                 # Rainbow + CV mask, seeds 1 2 3, 100k steps
    python run_final.py --algo a2       # the cheaper DQN variant
Runs several seeds in parallel when the GPU has room, otherwise one after another.
Resumable: a seed whose checkpoint.pt already exists is skipped (an interrupted seed restarts from scratch).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import torch

ALGOS = {
    "rainbow": dict(script="train_rainbow.py", steps="--total-timesteps", gib=4.6, out="runs/rainbow_final",
                    label="Rainbow + CV mask"),
    "a2": dict(script="train_masked.py", steps="--total-steps", gib=4.3, out="runs/a2_final",
               label="DQN + CV mask (A2)"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=ALGOS, default="rainbow")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--baseline", type=Path, default=Path("runs/baseline"))
    ap.add_argument("--parallel", type=int, default=0, help="0 = decide from free GPU memory")
    ap.add_argument("--val-episodes", type=int, default=500)
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--extra", default="", help="extra args for the training script (smoke tests only)")
    a = ap.parse_args()
    cfg = ALGOS[a.algo]
    out = a.out or Path(cfg["out"])

    if not all((a.baseline / f"s{s}" / "training.csv").exists() for s in a.seeds):
        print(f"WARNING: baseline CSVs for seeds {a.seeds} not found in {a.baseline} - the plot will be skipped "
              f"(copy runs/baseline from Drive, or: python train.py --seed N --output {a.baseline}/sN)", flush=True)
    free = torch.cuda.mem_get_info()[0] / 2**30 if torch.cuda.is_available() else 0.0
    par = a.parallel or (max(1, int(free // cfg["gib"])) if free else 1)
    print(f"algo={a.algo}  free GPU memory: {free:.1f} GiB -> {par} seed(s) in parallel", flush=True)
    out.mkdir(parents=True, exist_ok=True)

    todo = [s for s in a.seeds if not (out / f"s{s}" / "checkpoint.pt").exists()]
    running = {}
    while todo or running:
        while todo and len(running) < par:
            s = todo.pop(0)
            log = open(out / f"log_s{s}.txt", "w")
            cmd = [sys.executable, "-u", cfg["script"], "--seed", str(s), cfg["steps"], str(a.steps),
                   "--output", str(out / f"s{s}")] + a.extra.split()
            running[s] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log)
            print(f"started seed {s}", flush=True)
        time.sleep(60)
        for s, (p, log) in list(running.items()):
            last = (out / f"log_s{s}.txt").read_text().strip().splitlines()[-1:] or ["-"]
            print(f"  seed {s}: {last[0]}", flush=True)
            if p.poll() is not None:
                log.close()
                print(f"seed {s} finished with code {p.returncode}", flush=True)
                del running[s]

    if not a.no_validate:
        with open(out / "validation_500eps.txt", "w") as f:
            for s in a.seeds:
                for name in ("checkpoint.pt", "best.pt"):
                    ck = out / f"s{s}" / name
                    if ck.exists():
                        r = subprocess.run([sys.executable, "validate_agent.py", str(ck), "--episodes",
                                            str(a.val_episodes)], capture_output=True, text=True)
                        line = f"seed {s} {name}: " + " | ".join(r.stdout.strip().splitlines()[1:]) + (r.stderr[-200:] if r.returncode else "")
                        f.write(line + "\n")
                        print(line, flush=True)
    if all((a.baseline / f"s{s}" / "training.csv").exists() for s in a.seeds):
        r = subprocess.run([sys.executable, "plot_compare.py", "--baseline", str(a.baseline), "--ours", str(out),
                            "--seeds", *map(str, a.seeds), "--ours-label", cfg["label"],
                            "--out", "comparison_seeds123.png"], capture_output=True, text=True)
        print(r.stdout, r.stderr[-300:])
        (out / "metrics.txt").write_text(r.stdout)


if __name__ == "__main__":
    main()
