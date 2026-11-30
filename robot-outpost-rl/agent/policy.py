"""Greedy evaluation policy: raw RGB frame -> action. Parsing happens inside the agent."""
import numpy as np
import torch

from .frame_parser import FrameParser
from .qnet import QNet, make_feats, masked_argmax


class Policy:
    def __init__(self, model, device, use_mask=True):
        self.model, self.device, self.use_mask = model.eval(), device, use_mask
        self.parser = FrameParser()

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=True)
        a = ck["args"]
        model = QNet(a["arch"], not a["no_dueling"]).to(device)
        model.load_state_dict(ck["state_dict"])
        return cls(model, torch.device(device), not a["no_mask"])

    @torch.inference_mode()
    def act(self, obs):
        s, mask = self.parser(obs)
        if not self.use_mask:
            mask = np.ones(101, bool)
        o = torch.as_tensor(obs[None], device=self.device)
        f = torch.as_tensor(make_feats(s)[None], device=self.device)
        m = torch.as_tensor(mask[None], device=self.device)
        return int(masked_argmax(self.model(o, f, m), m).item())


def evaluate(policy, seeds):
    from env.gym_wrapper import RobotAlienGarden
    env, scores = RobotAlienGarden(), []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        score = 0.0
        while True:
            obs, r, te, tr, _ = env.step(policy.act(obs))
            score += r
            if te or tr:
                scores.append(score)
                break
    return np.array(scores)
