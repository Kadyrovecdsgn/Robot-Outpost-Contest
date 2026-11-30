"""Gymnasium wrapper: parses the RGB frame inside the agent side and exposes the standard action-mask convention
(info["action_mask"]) plus a few scalar features (info["feats"]). Uses pixels only."""
import gymnasium as gym

from .frame_parser import FrameParser
from .qnet import make_feats


class ParsedFrame(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.parser = FrameParser()

    def _annotate(self, obs, info):
        s, mask = self.parser(obs)
        info = dict(info)
        info["action_mask"], info["feats"] = mask, make_feats(s)
        return info

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        return obs, self._annotate(obs, info)

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return obs, r, term, trunc, self._annotate(obs, info)
