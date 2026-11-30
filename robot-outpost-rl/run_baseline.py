"""Runs the UNCHANGED train.train() and only adds progress output (no algorithmic change).

  python -u run_baseline.py --seed 1 --output runs/baseline/s1
"""
import argparse
import time
from pathlib import Path

import train as T
from env.gym_wrapper import RobotAlienGarden as _Env

T0 = time.time()


class _CountedEnv(_Env):
    """The first env created by train() is the training env; later ones are evaluation envs."""
    created = 0

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        _CountedEnv.created += 1
        self._is_train_env = _CountedEnv.created == 1
        self._n = 0

    def step(self, action):
        out = super().step(action)
        if self._is_train_env:
            self._n += 1
            if self._n % 2500 == 0:
                print(f"[progress] env step {self._n}/100000   elapsed {time.time() - T0:6.0f}s", flush=True)
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--total-steps", type=int, default=100000)
    ap.add_argument("--output", type=Path, default=Path("runs/baseline"))
    args = ap.parse_args()
    T.RobotAlienGarden = _CountedEnv
    print(f"[start] seed={args.seed} device={T.device()}", flush=True)
    T.train(args)
    print("[done]", flush=True)
