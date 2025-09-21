from __future__ import annotations
import gymnasium as gym
import numpy as np
import pandas as pd


class TQQQEnv(gym.Env):
"""
A simple RL environment for TQQQ trading.
State = features (z-scored indicators)
Action = {0: cash, 1: long full}
Reward = daily return * position
"""
metadata = {"render.modes": ["human"]}


def __init__(self, feat: pd.DataFrame, fee_bps: float = 1.0):
super().__init__()
self.feat = feat.copy()
self.fee = fee_bps / 1e4
self.idx = 0
self.position = 0.0


self.obs_cols = ["ix_ma_fast", "ix_ma_slow", "ix_mom", "tqqq_rsi", "tqqq_atr_pct"]
self.observation_space = gym.spaces.Box(low=-10, high=10, shape=(len(self.obs_cols),), dtype=np.float32)
self.action_space = gym.spaces.Discrete(2)


def reset(self, seed=None, options=None):
super().reset(seed=seed)
self.idx = 0
self.position = 0
obs = self._get_obs()
return obs, {}


def step(self, action):
prev_price = self.feat["tqqq_close"].iloc[self.idx]
self.idx += 1
done = self.idx >= len(self.feat) - 1
price = self.feat["tqqq_close"].iloc[self.idx]


# Action: 0=cash, 1=long
new_pos = 1.0 if action == 1 else 0.0
ret = (price / prev_price - 1.0)
trade_cost = abs(new_pos - self.position) * self.fee
reward = new_pos * ret - trade_cost
self.position = new_pos


obs = self._get_obs()
return obs, reward, done, False, {}


def _get_obs(self):
row = self.feat.iloc[self.idx][self.obs_cols]
return row.values.astype(np.float32)


def render(self):
print(f"Day {self.idx}, pos={self.position}")