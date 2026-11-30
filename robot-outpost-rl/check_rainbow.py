"""Unit check of the id-based n-step prioritized buffer:  python -m agent.check_rainbow"""
import numpy as np
import torch

from agent.qnet import N_ACTIONS, N_FEATS
from train_rainbow import PrioritizedReplayBuffer


def frame(stamp):
    f = np.full((3, 80, 160), stamp % 251, np.uint8)
    info = {"feats": np.array([stamp, 0, 0, 0], np.float32)[:N_FEATS],
            "action_mask": (np.arange(N_ACTIONS) % (1 + stamp % 5) == 0)}
    return f, info


def main(n=5, g=0.99):
    lengths = [7, 3, 12, 1, 9, 5, 6, 20]
    rb = PrioritizedReplayBuffer(300, torch.device("cpu"), n, g, frame_cap=400)
    rng = np.random.default_rng(0)
    expected, stamp = {}, 0
    for L in lengths:
        rews = rng.random(L).astype(np.float32)
        for k in range(L):
            o, io = frame(stamp + k)
            no, nio = frame(stamp + k + 1)
            rb.add(o, io, int(rng.integers(101)), float(rews[k]), no, nio, k == L - 1)
        for k in range(L):
            m = min(n, L - k)
            expected[stamp + k] = (stamp + k + m, sum(g**i * rews[k + i] for i in range(m)), k + m == L)
        stamp += L + 1
    assert rb.size == sum(lengths), (rb.size, sum(lengths))
    bad = 0
    for e in range(rb.size):
        s0 = int(rb.feats[rb.e_start[e], 0].item())
        nxt, rew, done = expected[s0]
        ok = (int(rb.feats[rb.e_next[e], 0].item()) == nxt
              and abs(rb.buffer_rewards[e] - rew) < 1e-5
              and bool(rb.buffer_dones[e]) == done
              and int(rb.frames[rb.e_start[e], 0, 0, 0]) == s0 % 251
              and int(rb.frames[rb.e_next[e], 0, 0, 0]) == nxt % 251
              and bool(rb.masks[rb.e_next[e]].equal(torch.from_numpy(frame(nxt)[1]["action_mask"]))))
        bad += not ok
    print(f"entries: {rb.size} (expected {sum(lengths)}), mismatching entries: {bad}")
    batch = rb.sample(16)
    print("sample shapes:", tuple(batch.observations.shape), tuple(batch.next_masks.shape), tuple(batch.weights.shape))
    assert bad == 0


if __name__ == "__main__":
    main()
