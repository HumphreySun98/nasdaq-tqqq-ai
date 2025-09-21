from __future__ import annotations
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

def train_ml_policy(feat: pd.DataFrame):
    df = feat.copy()
    df["y"] = (df["tqqq_close"].pct_change().shift(-1) > 0).astype(int)
    df = df.dropna()
    X = df[["ix_ma_fast","ix_ma_slow","ix_mom","tqqq_rsi","tqqq_atr_pct"]]
    y = df["y"]
    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X, y)
    return clf

def ml_positions(feat: pd.DataFrame, clf) -> pd.Series:
    X = feat[["ix_ma_fast","ix_ma_slow","ix_mom","tqqq_rsi","tqqq_atr_pct"]].dropna()
    proba = pd.Series(clf.predict_proba(X)[:,1], index=X.index)
    pos = (proba - 0.55).clip(lower=0)/0.45
    return pos.reindex(feat.index).fillna(0.0)
