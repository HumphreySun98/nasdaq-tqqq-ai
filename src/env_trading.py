from __future__ import annotations
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces


class TQQQTradingEnv(gym.Env):
metadata = {"render_modes": []}


def __init__(self, feat: pd.DataFrame, fee_bps: float = 1.0,
action_type: str = "discrete", reward_mode: str = "pnl",
dd_penalty: float = 2.0):
super().__init__()
self.df = feat.copy()
self.fee = fee_bps / 1e4
self.action_type = action_type
self.reward_mode = reward_mode
self.dd_penalty = dd_penalty


self.obs_cols = [
"ix_ma_fast", "ix_ma_slow", "ix_mom",
"tqqq_rsi", "tqqq_atr_pct"
]
self.prices = self.df["tqqq_close"].values.astype(np.float64)
self.returns = np.nan_to_num(self.df["tqqq_close"].pct_change().values, nan=0.0)
self.obs = self.df[self.obs_cols].values.astype(np.float32)


if action_type == "discrete":
self.action_space = spaces.Discrete(2) # 0=empty, 1=Full
else:
self.action_space = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
self.observation_space = spaces.Box(
low=-np.inf, high=np.inf, shape=(len(self.obs_cols),), dtype=np.float32
)


self.reset(seed=None)


def _position_from_action(self, a):
if self.action_type == "discrete":
return float(a)
return float(np.clip(a[0], 0.0, 1.0))


def reset(self, *, seed: int | None = None, options: dict | None = None):
super().reset(seed=seed)
self.i = 1 
self.pos = 0.0
self.equity = 1.0
self.peak = 1.0
self.prev_pos = 0.0
obs = self.obs[self.i]
return obs, {}


def step(self, action):
target = self._position_from_action(action)
trade_cost = abs(target - self.prev_pos) * self.fee


r = self.returns[self.i]
strat_ret = self.prev_pos * r - trade_cost
return obs, reward, terminated, False, info