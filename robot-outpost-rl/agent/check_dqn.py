"""Unit checks for the DQN pieces:  python -m agent.check_dqn"""
import torch
from train_masked import nstep, Replay


def main():
    torch.manual_seed(0)
    N, n, g = 60, 5, 0.99
    rew = torch.ones(N)
    done = torch.zeros(N)
    done[[9, 23, 24, 40]] = 1.0                  # episode ends (consecutive ends too)
    rew[[9, 23, 24, 40]] = torch.tensor([0.0, 1.0, 0.0, 1.0])
    idx = torch.arange(0, N - n)
    R, boot = nstep(rew, done, idx, n, g)
    bad = 0
    for i in idx.tolist():
        ret, alive = 0.0, 1.0
        for k in range(n):
            ret += alive * g ** k * rew[i + k].item()
            if done[i + k] > 0:
                alive = 0.0
                break
        bad += abs(ret - R[i].item()) > 1e-5 or abs(alive - boot[i].item()) > 1e-5
    print("n-step return/bootstrap mismatches:", bad, "of", len(idx))
    assert bad == 0


if __name__ == "__main__":
    main()
