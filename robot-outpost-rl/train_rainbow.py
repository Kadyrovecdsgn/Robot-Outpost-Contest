"""Rainbow (NoisyNets + Dueling + C51 + PER + n-step + Double) for the Recovery Battle env.

Adapted from CleanRL `cleanrl/rainbow_atari.py` (MIT, see LICENSE-CleanRL). Code marked `# CHANGED` differs from the original:
  * env: RobotAlienGarden + ParsedFrame wrapper (legal-action mask and scalars are parsed from the RGB frame);
  * 3x80x160 RGB input, scalars concatenated to the conv features, masked advantage mean and masked argmax;
  * replay stores every frame once (memory), keeps the mask/scalars, and flushes the n-step window at episode end
    (the original drops the last n-2 transitions of every episode);
  * vectorised C51 projection (scatter_add_ instead of a python loop), `gradient_steps` updates per env step;
  * evaluation protocol of the competition (50 greedy episodes every 10k steps, seeds 100000-100049) -> training.csv.
"""
import collections
import csv
import math
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro

from agent.qnet import N_ACTIONS, N_FEATS
from agent.wrappers import ParsedFrame
from env.gym_wrapper import RobotAlienGarden


@dataclass
class Args:
    seed: int = 1
    torch_deterministic: bool = True
    output: Path = Path("runs/rainbow")
    total_timesteps: int = 100000          # competition budget (hard cap, checked below)
    learning_rate: float = 1e-4
    buffer_size: int = 100000              # transitions (n-step entries); frames are stored once
    gamma: float = 0.99
    tau: float = 1.0
    target_network_frequency: int = 1000
    batch_size: int = 64
    learning_starts: int = 1000
    train_frequency: int = 1
    gradient_steps: int = 2                # CHANGED: updates per training step (replay ratio)
    n_step: int = 5
    prioritized_replay_alpha: float = 0.5
    prioritized_replay_beta: float = 0.4
    prioritized_replay_eps: float = 1e-6
    n_atoms: int = 51
    v_min: float = 0.0                     # CHANGED: returns are survival turns (reward scaled)
    v_max: float = 7.0
    reward_scale: float = 0.1              # CHANGED: +1 per turn -> 0.1, so discounted return <= 6.4 < v_max
    no_mask: bool = False                  # ablation: ignore the parsed legal-action mask
    eval_every: int = 10000
    eval_episodes: int = 50
    replay_device: str = "auto"            # where frames live: auto = same device as the network


class NoisyLinear(nn.Module):
    def __init__(self, in_features, out_features, std_init=0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init

        self.weight_mu = nn.Parameter(torch.FloatTensor(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.FloatTensor(out_features, in_features))
        self.register_buffer("weight_epsilon", torch.FloatTensor(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.FloatTensor(out_features))
        self.bias_sigma = nn.Parameter(torch.FloatTensor(out_features))
        self.register_buffer("bias_epsilon", torch.FloatTensor(out_features))
        # factorized gaussian noise
        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        mu_range = 1 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / math.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / math.sqrt(self.out_features))

    def reset_noise(self):
        self.weight_epsilon.normal_()
        self.bias_epsilon.normal_()

    def forward(self, input):
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return F.linear(input, weight, bias)



class NoisyDuelingDistributionalNetwork(nn.Module):
    def __init__(self, n_actions, n_atoms, v_min, v_max):                       # CHANGED
        super().__init__()
        self.n_atoms = n_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.delta_z = (v_max - v_min) / (n_atoms - 1)
        self.n_actions = n_actions
        self.register_buffer("support", torch.linspace(v_min, v_max, n_atoms))

        self.network = nn.Sequential(
            nn.Conv2d(3, 32, 8, stride=4),                                      # CHANGED: RGB
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        conv_output_size = 6144 + N_FEATS                                       # CHANGED: 80x160 input + scalars

        self.value_head = nn.Sequential(NoisyLinear(conv_output_size, 512), nn.ReLU(), NoisyLinear(512, n_atoms))

        self.advantage_head = nn.Sequential(
            NoisyLinear(conv_output_size, 512), nn.ReLU(), NoisyLinear(512, n_atoms * self.n_actions)
        )

    def forward(self, x, feats, mask):                                          # CHANGED
        h = torch.cat([self.network(x / 255.0), feats], dim=1)
        value = self.value_head(h).view(-1, 1, self.n_atoms)
        advantage = self.advantage_head(h).view(-1, self.n_actions, self.n_atoms)
        m = mask.unsqueeze(-1).float()                                          # mean over LEGAL actions only
        adv_mean = (advantage * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True)
        q_atoms = value + advantage - adv_mean
        q_dist = F.softmax(q_atoms, dim=2)
        return q_dist

    def reset_noise(self):
        for layer in self.value_head:
            if isinstance(layer, NoisyLinear):
                layer.reset_noise()
        for layer in self.advantage_head:
            if isinstance(layer, NoisyLinear):
                layer.reset_noise()

    def q_values(self, x, feats, mask):                                         # CHANGED: masked expected Q
        q = torch.sum(self(x, feats, mask) * self.support, dim=2)
        return q.masked_fill(~mask, float("-inf"))


PrioritizedBatch = collections.namedtuple(                                      # CHANGED: + feats / masks
    "PrioritizedBatch",
    ["observations", "feats", "masks", "next_observations", "next_feats", "next_masks",
     "actions", "rewards", "dones", "indices", "weights"],
)


class SumSegmentTree:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree_size = 2 * capacity - 1
        self.tree = np.zeros(self.tree_size, dtype=np.float32)

    def _propagate(self, idx):
        parent = (idx - 1) // 2
        while parent >= 0:
            self.tree[parent] = self.tree[parent * 2 + 1] + self.tree[parent * 2 + 2]
            parent = (parent - 1) // 2

    def update(self, idx, value):
        tree_idx = idx + self.capacity - 1
        self.tree[tree_idx] = value
        self._propagate(tree_idx)

    def total(self):
        return self.tree[0]

    def retrieve(self, value):
        idx = 0
        while idx * 2 + 1 < self.tree_size:
            left = idx * 2 + 1
            right = left + 1
            if value <= self.tree[left]:
                idx = left
            else:
                value -= self.tree[left]
                idx = right
        return idx - (self.capacity - 1)


# adapted from: https://github.com/openai/baselines/blob/master/baselines/common/segment_tree.py
class MinSegmentTree:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree_size = 2 * capacity - 1
        self.tree = np.full(self.tree_size, float("inf"), dtype=np.float32)

    def _propagate(self, idx):
        parent = (idx - 1) // 2
        while parent >= 0:
            self.tree[parent] = min(self.tree[parent * 2 + 1], self.tree[parent * 2 + 2])
            parent = (parent - 1) // 2

    def update(self, idx, value):
        tree_idx = idx + self.capacity - 1
        self.tree[tree_idx] = value
        self._propagate(tree_idx)

    def min(self):
        return self.tree[0]



class PrioritizedReplayBuffer:
    """CHANGED vs CleanRL: frames/scalars/masks are stored once per frame id; entries only hold ids."""

    def __init__(self, capacity, device, n_step, gamma, alpha=0.6, beta=0.4, eps=1e-6, frame_cap=None):
        self.capacity, self.device, self.n_step, self.gamma = capacity, device, n_step, gamma
        self.alpha, self.beta, self.eps = alpha, beta, eps
        frame_cap = frame_cap or int(capacity * 1.2) + 64
        self.frames = torch.zeros((frame_cap, 3, 80, 160), dtype=torch.uint8, device=device)
        self.feats = torch.zeros((frame_cap, N_FEATS), dtype=torch.float32, device=device)
        self.masks = torch.zeros((frame_cap, N_ACTIONS), dtype=torch.bool, device=device)
        self.frame_cap, self.fctr = frame_cap, 0

        self.e_start = np.zeros(capacity, dtype=np.int64)
        self.e_next = np.zeros(capacity, dtype=np.int64)
        self.buffer_actions = np.zeros(capacity, dtype=np.int64)
        self.buffer_rewards = np.zeros(capacity, dtype=np.float32)
        self.buffer_dones = np.zeros(capacity, dtype=np.bool_)

        self.pos = 0
        self.size = 0
        self.max_priority = 1.0

        self.sum_tree = SumSegmentTree(capacity)
        self.min_tree = MinSegmentTree(capacity)

        # For n-step returns
        self.n_step_buffer = deque(maxlen=n_step)

    def _store_frame(self, i, obs, info):
        assert i < self.frame_cap, "frame buffer overflow"
        self.frames[i] = torch.from_numpy(obs).to(self.device)
        self.feats[i] = torch.from_numpy(info["feats"]).to(self.device)
        self.masks[i] = torch.from_numpy(info["action_mask"]).to(self.device)

    def _get_n_step_info(self):
        reward = 0.0
        next_id = self.n_step_buffer[-1][3]
        done = self.n_step_buffer[-1][4]

        for i in range(len(self.n_step_buffer)):
            reward += self.gamma**i * self.n_step_buffer[i][2]
            if self.n_step_buffer[i][4]:
                next_id = self.n_step_buffer[i][3]
                done = True
                break
        return reward, next_id, done

    def _push(self):
        reward, next_id, done = self._get_n_step_info()
        idx = self.pos
        self.e_start[idx] = self.n_step_buffer[0][0]
        self.e_next[idx] = next_id
        self.buffer_actions[idx] = self.n_step_buffer[0][1]
        self.buffer_rewards[idx] = reward
        self.buffer_dones[idx] = done

        priority = self.max_priority**self.alpha
        self.sum_tree.update(idx, priority)
        self.min_tree.update(idx, priority)

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def add(self, obs, info, action, reward, next_obs, next_info, done):
        i = self.fctr
        self._store_frame(i, obs, info)
        self._store_frame(i + 1, next_obs, next_info)
        self.fctr = i + (2 if done else 1)       # a non-terminal next frame is re-written as the next obs (same data)
        self.n_step_buffer.append((i, action, reward, i + 1, done))

        if done:                                  # CHANGED: flush every (shorter) window; CleanRL dropped them
            while self.n_step_buffer:
                self._push()
                self.n_step_buffer.popleft()
        elif len(self.n_step_buffer) == self.n_step:
            self._push()

    def sample(self, batch_size):
        indices = []
        p_total = self.sum_tree.total()
        if not np.isfinite(p_total) or p_total <= 0:                                   # CHANGED
            raise RuntimeError(f"PER sum tree corrupted: total priority = {p_total}")
        segment = p_total / batch_size

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            upperbound = np.random.uniform(a, b)
            idx = self.sum_tree.retrieve(upperbound)
            indices.append(idx)

        s = torch.from_numpy(self.e_start[indices]).to(self.device)
        n = torch.from_numpy(self.e_next[indices]).to(self.device)
        d = self.device if isinstance(self.device, torch.device) else torch.device(self.device)
        samples = {
            "observations": self.frames[s], "feats": self.feats[s], "masks": self.masks[s],
            "next_observations": self.frames[n], "next_feats": self.feats[n], "next_masks": self.masks[n],
            "actions": torch.from_numpy(self.buffer_actions[indices]).to(d).unsqueeze(1),
            "rewards": torch.from_numpy(self.buffer_rewards[indices]).to(d).unsqueeze(1),
            "dones": torch.from_numpy(self.buffer_dones[indices]).to(d).unsqueeze(1),
        }

        probs = np.array([self.sum_tree.tree[idx + self.capacity - 1] for idx in indices])
        probs = np.maximum(probs, 1e-12)                                                  # CHANGED: no inf weights
        weights = (self.size * probs / p_total) ** -self.beta
        weights = weights / weights.max()
        samples["weights"] = torch.from_numpy(weights).to(d).unsqueeze(1)
        samples["indices"] = indices

        return PrioritizedBatch(**samples)

    def update_priorities(self, indices, priorities):
        # CHANGED: a non-finite priority would poison the sum tree (p_total=nan -> uniform() OverflowError)
        priorities = np.nan_to_num(np.abs(priorities), nan=self.max_priority, posinf=self.max_priority) + self.eps
        self.max_priority = max(self.max_priority, priorities.max())

        for idx, priority in zip(indices, priorities):
            priority = priority**self.alpha
            self.sum_tree.update(idx, priority)
            self.min_tree.update(idx, priority)



class RainbowPolicy:
    """Greedy (noise-free) policy from raw frames; parsing happens inside the agent."""

    def __init__(self, net, device, no_mask=False):
        from agent.frame_parser import FrameParser
        from agent.qnet import make_feats
        self.net, self.device, self.no_mask = net, device, no_mask
        self.parser, self.make_feats = FrameParser(), make_feats

    @torch.inference_mode()
    def act(self, obs):
        s, mask = self.parser(obs)
        if self.no_mask:
            mask = np.ones(N_ACTIONS, bool)
        o = torch.as_tensor(obs[None], device=self.device)
        f = torch.as_tensor(self.make_feats(s)[None], device=self.device)
        m = torch.as_tensor(mask[None], device=self.device)
        return int(self.net.q_values(o, f, m).argmax(1).item())

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=True)
        a = ck["args"]
        net = NoisyDuelingDistributionalNetwork(N_ACTIONS, a["n_atoms"], a["v_min"], a["v_max"]).to(device)
        net.load_state_dict(ck["state_dict"])
        return cls(net.eval(), torch.device(device), a["no_mask"])


def save(path, q_network, args):
    a = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    torch.save({"algo": "rainbow", "state_dict": q_network.state_dict(), "args": a}, path)


if __name__ == "__main__":
    from agent.policy import evaluate

    args = tyro.cli(Args)
    assert 1 <= args.total_timesteps <= 100000, "budget is 100k env steps"
    args.output.mkdir(parents=True, exist_ok=True)

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    torch.set_num_threads(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rdev = device if args.replay_device == "auto" else torch.device(args.replay_device)

    envs = ParsedFrame(RobotAlienGarden())                                       # CHANGED: single env, parsed frame
    ones = np.ones(N_ACTIONS, bool)

    def fix(info):                                                               # ablation: hide the mask
        if args.no_mask:
            info = dict(info)
            info["action_mask"] = ones
        return info

    q_network = NoisyDuelingDistributionalNetwork(N_ACTIONS, args.n_atoms, args.v_min, args.v_max).to(device)
    optimizer = optim.Adam(q_network.parameters(), lr=args.learning_rate, eps=1.5e-4)
    target_network = NoisyDuelingDistributionalNetwork(N_ACTIONS, args.n_atoms, args.v_min, args.v_max).to(device)
    target_network.load_state_dict(q_network.state_dict())

    rb = PrioritizedReplayBuffer(
        args.buffer_size,
        rdev,
        args.n_step,
        args.gamma,
        args.prioritized_replay_alpha,
        args.prioritized_replay_beta,
        args.prioritized_replay_eps,
        frame_cap=int(args.total_timesteps * 1.05) + 64,  # episodes last >= 28 steps -> <= 3.6% extra frames
    )

    policy = RainbowPolicy(q_network, device, args.no_mask)
    csv_file = (args.output / "training.csv").open("w", newline="")
    writer = csv.writer(csv_file)
    writer.writerow(("steps", "validation_mean_survival", "validation_win_rate"))
    best, ep_ret, ep_rets, losses, skipped = -1.0, 0.0, [], [], 0
    start_time = time.time()

    # TRY NOT TO MODIFY: start the game
    obs, info = envs.reset(seed=args.seed)
    info = fix(info)
    for global_step in range(args.total_timesteps):
        # anneal PER beta to 1
        rb.beta = min(
            1.0, args.prioritized_replay_beta + global_step * (1.0 - args.prioritized_replay_beta) / args.total_timesteps
        )

        # ALGO LOGIC: put action logic here (NoisyNets explore; masked argmax over legal actions)
        with torch.no_grad():
            o = torch.as_tensor(obs[None], device=device)
            f = torch.as_tensor(info["feats"][None], device=device)
            m = torch.as_tensor(info["action_mask"][None], device=device)
            action = int(q_network.q_values(o, f, m).argmax(1).item())

        # TRY NOT TO MODIFY: execute the game and log data.
        next_obs, reward, term, trunc, next_info = envs.step(action)
        next_info = fix(next_info)
        done = term or trunc
        ep_ret += reward
        rb.add(obs, info, action, reward * args.reward_scale, next_obs, next_info, done)

        # TRY NOT TO MODIFY: CRUCIAL step easy to overlook
        if done:
            ep_rets.append(ep_ret)
            ep_ret = 0.0
            obs, info = envs.reset()
            info = fix(info)
        else:
            obs, info = next_obs, next_info
        steps = global_step + 1

        # ALGO LOGIC: training.
        if global_step > args.learning_starts:
            if global_step % args.train_frequency == 0:
                for _ in range(args.gradient_steps):
                    # reset the noise for both networks
                    q_network.reset_noise()
                    target_network.reset_noise()
                    data = rb.sample(args.batch_size)

                    with torch.no_grad():
                        next_dist = target_network(data.next_observations, data.next_feats, data.next_masks)
                        support = target_network.support  # [n_atoms]

                        # double q-learning (argmax only over LEGAL actions of the next state)
                        next_dist_online = q_network(data.next_observations, data.next_feats, data.next_masks)
                        next_q_online = torch.sum(next_dist_online * support, dim=2)
                        next_q_online = next_q_online.masked_fill(~data.next_masks, float("-inf"))
                        best_actions = torch.argmax(next_q_online, dim=1)  # [B]
                        next_pmfs = next_dist[torch.arange(args.batch_size), best_actions]  # [B, n_atoms]

                        # compute the n-step Bellman update.
                        gamma_n = args.gamma**args.n_step
                        next_atoms = data.rewards + gamma_n * support * (1 - data.dones.float())
                        tz = next_atoms.clamp(q_network.v_min, q_network.v_max)

                        # projection
                        delta_z = q_network.delta_z
                        b = (tz - q_network.v_min) / delta_z  # shape: [B, n_atoms]
                        l = b.floor().clamp(0, args.n_atoms - 1)
                        u = b.ceil().clamp(0, args.n_atoms - 1)

                        # (l == u).float() handles the case where bj is exactly an integer
                        d_m_l = (u.float() + (l == b).float() - b) * next_pmfs  # [B, n_atoms]
                        d_m_u = (b - l) * next_pmfs  # [B, n_atoms]

                        target_pmfs = torch.zeros_like(next_pmfs)               # CHANGED: vectorised projection
                        target_pmfs.scatter_add_(1, l.long(), d_m_l)
                        target_pmfs.scatter_add_(1, u.long(), d_m_u)

                    dist = q_network(data.observations, data.feats, data.masks)
                    pred_dist = dist.gather(1, data.actions.unsqueeze(-1).expand(-1, -1, args.n_atoms)).squeeze(1)
                    log_pred = torch.log(pred_dist.clamp(min=1e-5, max=1 - 1e-5))

                    loss_per_sample = -(target_pmfs * log_pred).sum(dim=1)
                    loss = (loss_per_sample * data.weights.squeeze(1).float()).mean()

                    if not torch.isfinite(loss):                                      # CHANGED: skip a poisoned update
                        skipped += 1
                        continue
                    # update priorities
                    new_priorities = loss_per_sample.detach().cpu().numpy()
                    rb.update_priorities(data.indices, new_priorities)
                    losses.append(loss.item())

                    # optimize the model
                    optimizer.zero_grad()
                    loss.backward()
                    gnorm = torch.nn.utils.clip_grad_norm_(q_network.parameters(), float("inf"))  # measures only
                    if not torch.isfinite(gnorm):                                     # CHANGED
                        optimizer.zero_grad()
                        skipped += 1
                        continue
                    optimizer.step()

            # update target network
            if global_step % args.target_network_frequency == 0:
                for target_param, param in zip(target_network.parameters(), q_network.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1.0 - args.tau) * target_param.data)

        if steps % 2500 == 0:
            print(f"[{steps:6d}] loss={np.mean(losses[-500:]) if losses else float('nan'):.4f} "
                  f"train_ret(last20)={np.mean(ep_rets[-20:]):5.1f} skipped={skipped} SPS={steps / (time.time() - start_time):5.1f}", flush=True)
        if steps % args.eval_every == 0:
            q_network.eval()
            sc = evaluate(policy, range(100000, 100000 + args.eval_episodes))
            q_network.train()
            writer.writerow((steps, sc.mean(), (sc == 100).mean()))
            csv_file.flush()
            print(f"EVAL {steps} mean={sc.mean():.2f} wins={(sc == 100).mean():.2f}", flush=True)
            if sc.mean() > best:
                best = sc.mean()
                save(args.output / "best.pt", q_network, args)

    save(args.output / "checkpoint.pt", q_network, args)
    csv_file.close()
