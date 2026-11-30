"""Evaluate a train_masked.py checkpoint on 500 fixed episodes (seeds 200000-200499), like validation.py."""
import argparse

import torch

from agent.policy import Policy, evaluate


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--first-seed", type=int, default=200000)
    a = ap.parse_args()
    torch.set_num_threads(1)
    algo = torch.load(a.checkpoint, map_location="cpu", weights_only=True).get("algo", "dqn")
    if algo == "rainbow":
        from train_rainbow import RainbowPolicy
        policy = RainbowPolicy.load(a.checkpoint, "cpu")
    else:
        policy = Policy.load(a.checkpoint, "cpu")
    scores = evaluate(policy, range(a.first_seed, a.first_seed + a.episodes))
    print(f"Episodes: {len(scores)}\nMean return: {scores.mean():.2f}/100\nWins: {(scores == 100).sum()}/{len(scores)}")
