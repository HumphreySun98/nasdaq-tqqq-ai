from __future__ import annotations
import pandas as pd

def backtest(close: pd.Series, positions: pd.Series, fee_bps: float = 1.0,
             stop_loss: float | None = None, take_profit: float | None = None):
    df = pd.DataFrame({"close": close}).copy()
    pos = positions.reindex(df.index).fillna(0.0)
    ret = df["close"].pct_change().fillna(0.0)

    trades = pos.diff().abs().fillna(pos.abs())
    cost = trades * (fee_bps / 1e4)

    if stop_loss is not None:
        ret = ret.clip(lower=-stop_loss)
    if take_profit is not None:
        ret = ret.clip(upper=take_profit)

    strat_ret = pos.shift(1).fillna(0.0) * ret - cost
    equity = (1 + strat_ret).cumprod()
    peak = equity.cummax()
    drawdown = equity / peak - 1

    stats = {
        "CAGR": (equity.iloc[-1]) ** (252 / len(equity)) - 1,
        "Vol": strat_ret.std() * (252 ** 0.5),
        "Sharpe": (strat_ret.mean() / (strat_ret.std() + 1e-9)) * (252 ** 0.5),
        "MaxDD": drawdown.min(),
        "Trades": int((trades > 1e-9).sum()),
    }
    return equity, strat_ret, drawdown, pd.Series(stats)
