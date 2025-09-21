from __future__ import annotations
import yaml
from src.data import load_pair
from src.features import build_features
from src.policy_rl import train_rl


if __name__ == "__main__":
with open("config.yaml", "r") as f:
cfg = yaml.safe_load(f)
df = load_pair(cfg["index_symbol"], cfg["asset_symbol"], cfg["start_date"], cfg.get("end_date"))
feat = build_features(df, cfg["ma_fast"], cfg["ma_slow"], cfg["rsi_len"], cfg["atr_len"])
path = train_rl(feat, cfg, fee_bps=cfg["fee_bps"])
print("Model saved to:", path)