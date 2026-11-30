"""DQN with a CV-derived legal-action mask (A1) and the DQN-family upgrades (A2).

Agent code only sees RGB frames; legal actions and scalars are parsed from pixels (agent/frame_parser.py).
Env-step budget: every env.step() of training counts (random warm-up included). Evaluation episodes do not.
Evaluation protocol identical to the baseline: every 10k steps, 50 greedy episodes, seeds 100000-100049.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agent.frame_parser import FrameParser
from agent.policy import Policy, evaluate
from agent.qnet import N_FEATS, QNet, make_feats, masked_argmax
from env.gym_wrapper import RobotAlienGarden


def nstep(rew, done, idx, n, gamma):
    """n-step discounted return and bootstrap flag for transitions starting at idx (all on one device).
    rew/done: (N,) tensors; transition i = (state i, action i, rew[i], done[i]). Returns R (B,), boot (B,)."""
    ar = torch.arange(n, device=idx.device)
    ii = idx[:, None] + ar
    r, d = rew[ii], done[ii]
    alive_after = torch.cumprod(1.0 - d, dim=1)                       # no terminal up to and including step k
    alive_before = torch.cat([torch.ones_like(d[:, :1]), alive_after[:, :-1]], dim=1)
    R = (gamma ** ar.float() * r * alive_before).sum(1)
    return R, alive_after[:, -1]


class Replay:
    """Flat (non-wrapping) buffer indexed by env step; capacity covers the whole 100k budget."""

    def __init__(self, cap, dev):
        self.obs = torch.zeros((cap, 3, 80, 160), dtype=torch.uint8, device=dev)
        self.feats = torch.zeros((cap, N_FEATS), device=dev)
        self.mask = torch.zeros((cap, 101), dtype=torch.bool, device=dev)
        self.act = torch.zeros(cap, dtype=torch.long, device=dev)
        self.rew = torch.zeros(cap, device=dev)
        self.done = torch.zeros(cap, device=dev)
        self.dev = dev

    def put_state(self, i, obs, feats, mask):
        self.obs[i] = torch.from_numpy(obs).to(self.dev)
        self.feats[i] = torch.from_numpy(feats).to(self.dev)
        self.mask[i] = torch.from_numpy(mask).to(self.dev)

    def put_transition(self, i, a, r, d):
        self.act[i], self.rew[i], self.done[i] = a, r, float(d)


def train(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    parser, env = FrameParser(), RobotAlienGarden()
    q, tgt = QNet(args.arch, not args.no_dueling).to(dev), QNet(args.arch, not args.no_dueling).to(dev)
    tgt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=args.lr)
    buf = Replay(args.total_steps + args.n_step + 2, dev)
    full = np.ones(101, bool)

    def observe(obs):
        s, mask = parser(obs)
        return make_feats(s), (full if args.no_mask else mask)

    def choose(obs, feats, mask, eps):
        if rng.random() < eps:
            legal = np.flatnonzero(mask)
            if rng.random() < args.p_wait or len(legal) == 1:
                return 0
            return int(rng.choice(legal[legal != 0]))
        with torch.no_grad():
            o, f, m = (torch.as_tensor(x[None], device=dev) for x in (obs, feats, mask))
            return int(masked_argmax(q(o, f, m), m).item())

    def update(cur):
        hi = cur - args.n_step + 1                                    # idx + n must be a stored state (<= cur = last stored)
        idx = torch.randint(0, hi, (args.batch,), device=dev)
        R, boot = nstep(buf.rew, buf.done, idx, args.n_step, args.gamma)
        nxt = idx + args.n_step
        with torch.no_grad():
            if args.no_double:
                qn = tgt(buf.obs[nxt], buf.feats[nxt], buf.mask[nxt]).masked_fill(~buf.mask[nxt], float("-inf")).max(1).values
            else:
                a_star = masked_argmax(q(buf.obs[nxt], buf.feats[nxt], buf.mask[nxt]), buf.mask[nxt])
                qn = tgt(buf.obs[nxt], buf.feats[nxt], buf.mask[nxt]).gather(1, a_star[:, None]).squeeze(1)
            y = args.reward_scale * R + boot * args.gamma ** args.n_step * qn
        pred = q(buf.obs[idx], buf.feats[idx], buf.mask[idx]).gather(1, buf.act[idx][:, None]).squeeze(1)
        loss = F.smooth_l1_loss(pred, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q.parameters(), 10.0)
        opt.step()
        return loss.item()

    policy = Policy(q, dev, not args.no_mask)

    def run_eval(seeds):
        sc = evaluate(policy, seeds)
        q.train()
        return sc

    obs, _ = env.reset(seed=args.seed)
    feats, mask = observe(obs)
    ep_ret, ep_rets, losses, upd_acc, t0 = 0.0, [], [], 0.0, time.time()
    best = -1.0
    files = [(args.output / "training.csv").open("w", newline="")]
    w = csv.writer(files[0])
    w.writerow(("steps", "validation_mean_survival", "validation_win_rate"))
    if args.dense_every:
        files.append((args.output / "dense.csv").open("w", newline=""))
        wd = csv.writer(files[1])
        wd.writerow(("steps", "mean", "win_rate"))

    for step in range(args.total_steps):
        buf.put_state(step, obs, feats, mask)
        eps = max(args.eps_end, 1 - (1 - args.eps_end) * step / args.eps_decay_steps)
        a = choose(obs, feats, mask, eps)
        nobs, r, term, trunc, _ = env.step(a)
        done = term or trunc
        buf.put_transition(step, a, r, done)
        ep_ret += r
        if done:
            ep_rets.append(ep_ret)
            ep_ret = 0.0
            nobs, _ = env.reset()
        obs = nobs
        feats, mask = observe(obs)
        steps = step + 1

        if steps > args.learning_starts and step >= args.n_step + 1:
            upd_acc += args.utd
            while upd_acc >= 1.0:
                losses.append(update(step))       # last stored state index is `step` (state step+1 is stored next iter)
                upd_acc -= 1.0
        if steps % args.target_update == 0:
            tgt.load_state_dict(q.state_dict())
        if steps % 2500 == 0:
            print(f"[{steps:6d}] eps={eps:.2f} loss={np.mean(losses[-500:]) if losses else float('nan'):.4f} "
                  f"train_ret(last20)={np.mean(ep_rets[-20:]):5.1f} {steps / (time.time() - t0):5.1f} steps/s", flush=True)
        if steps % args.eval_every == 0:
            sc = run_eval(range(100000, 100000 + args.eval_episodes))
            w.writerow((steps, sc.mean(), (sc == 100).mean()))
            files[0].flush()
            print(f"EVAL {steps} mean={sc.mean():.2f} wins={(sc == 100).mean():.2f}", flush=True)
            if sc.mean() > best:
                best = sc.mean()
                torch.save({"state_dict": q.state_dict(), "args": vars(args) | {"output": str(args.output)}}, args.output / "best.pt")
        if args.dense_every and steps % args.dense_every == 0:
            sc = run_eval(range(300000, 300100))
            wd.writerow((steps, sc.mean(), (sc == 100).mean()))
            files[1].flush()
    torch.save({"state_dict": q.state_dict(), "args": vars(args) | {"output": str(args.output)}}, args.output / "checkpoint.pt")
    for f in files:
        f.close()


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total-steps", type=int, default=100000)
    p.add_argument("--output", type=Path, default=Path("runs/masked"))
    p.add_argument("--arch", choices=("nature", "impala"), default="nature")
    p.add_argument("--no-mask", action="store_true", help="ablation: ignore the parsed mask")
    p.add_argument("--no-double", action="store_true")
    p.add_argument("--no-dueling", action="store_true")
    p.add_argument("--n-step", type=int, default=5)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--reward-scale", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--utd", type=float, default=2.0, help="gradient updates per env step")
    p.add_argument("--learning-starts", type=int, default=1000)
    p.add_argument("--target-update", type=int, default=500, help="env steps between hard target copies")
    p.add_argument("--eps-end", type=float, default=0.05)
    p.add_argument("--eps-decay-steps", type=int, default=25000)
    p.add_argument("--p-wait", type=float, default=0.5, help="exploration: probability that a random action is 'wait'")
    p.add_argument("--eval-every", type=int, default=10000)
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--dense-every", type=int, default=0, help="extra eval (100 eps, seeds 300000+) every N steps")
    a = p.parse_args(argv)
    assert 1 <= a.total_steps <= 100000, "budget is 100k env steps"
    return a


if __name__ == "__main__":
    train(get_args())
