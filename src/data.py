from __future__ import annotations
import pandas as pd
import yfinance as yf
from .utils import parse_date

def load_ohlc(symbol: str, start: str, end: str | None = None) -> pd.DataFrame:
    start = parse_date(start); end = parse_date(end)
    df = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=False)
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise RuntimeError(f"No data for {symbol}")
    return df.rename(columns=str.lower)

def load_pair(index_symbol: str, asset_symbol: str, start: str, end: str | None = None):
    ix = load_ohlc(index_symbol, start, end)
    tq = load_ohlc(asset_symbol, start, end)
    df = pd.DataFrame(index=ix.index.union(tq.index)).sort_index()
    df["ix_close"] = ix["close"]
    df["tqqq_close"] = tq["close"]
    df["tqqq_high"] = tq["high"]
    df["tqqq_low"]  = tq["low"]
    df["tqqq_open"] = tq["open"]
    df["tqqq_adj_close"] = tq.get("adj close", tq["close"])
    return df.dropna()
