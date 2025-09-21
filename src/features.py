from __future__ import annotations
import pandas as pd

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = up / down.replace(0, 1e-9)
    return 100 - (100 / (1 + rs))

def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev = close.shift(1)
    tr = pd.concat([(high-low), (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False).mean()

def build_features(df: pd.DataFrame, ma_fast: int, ma_slow: int, rsi_len: int, atr_len: int) -> pd.DataFrame:
    out = df.copy()
    out["ix_ma_fast"] = out["ix_close"].rolling(ma_fast).mean()
    out["ix_ma_slow"] = out["ix_close"].rolling(ma_slow).mean()
    out["ix_trend"]   = (out["ix_ma_fast"] > out["ix_ma_slow"]).astype(int)
    out["ix_mom"]     = out["ix_close"].pct_change(10)
    out["tqqq_rsi"]   = rsi(out["tqqq_close"], rsi_len)
    out["tqqq_atr"]   = atr(out["tqqq_high"], out["tqqq_low"], out["tqqq_close"], atr_len)
    out["tqqq_atr_pct"] = out["tqqq_atr"] / out["tqqq_close"]
    return out.dropna()
