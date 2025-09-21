from __future__ import annotations
import os
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from .env_trading import TQQQTradingEnv




def train_rl(feat: pd.DataFrame, cfg: dict, fee_bps: float):
def make_env():
return TQQQTradingEnv(
feat=feat,
fee_bps=fee_bps,
action_type=cfg.get("action", {}).get("type", "discrete"),
reward_mode=cfg.get("reward", {}).get("mode", "pnl"),
dd_penalty=cfg.get("reward", {}).get("dd_penalty", 2.0),
)
env = DummyVecEnv([make_env])


model = PPO(
"MlpPolicy",
env,
learning_rate=cfg["rl_train"]["learning_rate"],
n_steps=cfg["rl_train"]["n_steps"],
batch_size=cfg["rl_train"]["batch_size"],
gamma=cfg["rl_train"]["gamma"],
gae_lambda=cfg["rl_train"]["gae_lambda"],
clip_range=cfg["rl_train"]["clip_range"],
ent_coef=cfg["rl_train"]["ent_coef"],
vf_coef=cfg["rl_train"]["vf_coef"],
seed=cfg["rl_train"].get("seed", 42),
verbose=1,
)


model.learn(total_timesteps=cfg["rl_train"]["total_timesteps"])


os.makedirs("models", exist_ok=True)
path = cfg.get("rl_model_path", "models/ppo_tqqq.zip")
model.save(path)
return path




def rl_positions_from_model(feat: pd.DataFrame, cfg: dict) -> pd.Series:
model = PPO.load(cfg.get("rl_model_path", "models/ppo_tqqq.zip"))
env = TQQQTradingEnv(
feat=feat,
fee_bps=cfg.get("fee_bps", 1.0),
action_type=cfg.get("action", {}).get("type", "discrete"),
reward_mode=cfg.get("reward", {}).get("mode", "pnl"),
dd_penalty=cfg.get("reward", {}).get("dd_penalty", 2.0),
)
obs, _ = env.reset()
import numpy as np
positions = []
for _ in range(len(env.obs) - 2):
action, _ = model.predict(obs, deterministic=True)
positions.append(env._position_from_action(action))
obs, _, done, _, _ = env.step(action)
if done:
break
idx = feat.index
return pos