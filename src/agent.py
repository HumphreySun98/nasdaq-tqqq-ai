from __future__ import annotations

import argparse
import os
import sys
import yaml
import pandas as pd
import matplotlib.pyplot as plt

from .data import load_pair
from .features import build_features
from .policy_rules import generate_positions
from .policy_ml import train_ml_policy, ml_positions

# RL when policy=rl 
try:
    from .policy_rl import rl_positions_from_model
    _RL_AVAILABLE = True
except Exception:
    _RL_AVAILABLE = False


def _read_config(path: str) -> dict:
    if not os.path.exists(path):
        print(f"[ERROR] config file not found: {path}", file=sys.stderr)
        sys.exit(1)
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _resolve_dates(cfg: dict, start: str | None, end: str | None) -> tuple[str | None, str | None]:
    s = start or cfg.get("start_date")
    e = end or cfg.get("end_date")
    return s, e


def _select_positions(policy: str, feat: pd.DataFrame, cfg: dict) -> pd.Series:
    policy = (policy or "rules").lower()

    if policy == "ml":
        clf = train_ml_policy(feat) 
        return ml_positions(feat, clf)

    if policy == "rl":
        if not _RL_AVAILABLE:
            raise RuntimeError(
                "RL modules not available. Install extra deps (stable-baselines3, torch, gymnasium) "
                "and ensure src/policy_rl.py/env_trading.py exist."
            )
        return rl_positions_from_model(feat, cfg)

    return generate_positions(
        feat,
        atr_vol_thresh=cfg.get("atr_vol_thresh", 0.03),
        max_position=cfg.get("max_position", 1.0),
    )


def _backtest(close: pd.Series, positions: pd.Series, cfg: dict):
    from .backtest import backtest
    equity, strat_ret, drawdown, stats = backtest(
        close=close,
        positions=positions,
        fee_bps=cfg.get("fee_bps", 1.0),
        stop_loss=cfg.get("stop_loss", None),
        take_profit=cfg.get("take_profit", None),
    )
    return equity, strat_ret, drawdown, stats


def run(config_path: str, start: str | None, end: str | None, mode: str, plot: bool):
    cfg = _read_config(config_path)
    start, end = _resolve_dates(cfg, start, end)
    df = load_pair(cfg["index_symbol"], cfg["asset_symbol"], start, end)
    feat = build_features(
        df,
        ma_fast=cfg.get("ma_fast", 50),
        ma_slow=cfg.get("ma_slow", 200),
        rsi_len=cfg.get("rsi_len", 14),
        atr_len=cfg.get("atr_len", 14),
    )
    positions = _select_positions(cfg.get("policy", "rules"), feat, cfg)
    equity, strat_ret, dd, stats = _backtest(
        close=feat["tqqq_close"],
        positions=positions,
        cfg=cfg,
    )
    latest_ts = feat.index[-1]
    latest_pos = float(positions.iloc[-1])
    decision = "BUY/HOLD" if latest_pos > 0 else "CASH"

    print("----------------------------------------")
    print(f"Date:      {latest_ts.date()}")
    print(f"Policy:    {cfg.get('policy', 'rules')}")
    print(f"Decision:  {decision} | Target position: {round(latest_pos, 2)}")
    print("------------ Stats (backtest) ---------")
    for k, v in stats.items():
        if isinstance(v, float):
            if k in ("CAGR", "Vol", "Sharpe", "MaxDD"):
                print(f"{k:>8}: {v: .4f}")
            else:
                print(f"{k:>8}: {v}")
        else:
            print(f"{k:>8}: {v}")
    print("----------------------------------------")
#plot
    if plot:
        ax1 = equity.plot(title="TQQQ Strategy Equity Curve")
        ax1.set_xlabel("")
        plt.tight_layout()
        plt.show()

    if mode == "daily":
        out_dir = cfg.get("signals_dir", "signals")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"signal_{latest_ts.date()}.csv")
        pd.DataFrame(
            {
                "date": [latest_ts.date()],
                "decision": [decision],
                "target": [latest_pos],
                "policy": [cfg.get("policy", "rules")],
            }
        ).to_csv(out_path, index=False)
        print(f"[INFO] Daily signal saved -> {out_path}")


def main():
    p = argparse.ArgumentParser(description="NASDAQ-following TQQQ Agent")
    p.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    p.add_argument("--start", default=None, help="Override start date (YYYY-MM-DD | today)")
    p.add_argument("--end", default=None, help="Override end date (YYYY-MM-DD | today)")
    p.add_argument("--mode", default="backtest", choices=["backtest", "daily"], help="Run backtest or output today's signal")
    p.add_argument("--plot", action="store_true", help="Plot equity curve")
    args = p.parse_args()

    run(args.config, args.start, args.end, args.mode, args.plot)


if __name__ == "__main__":
    main()
