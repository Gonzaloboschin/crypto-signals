import numpy as np
import pandas as pd

def make_features(df: pd.DataFrame, windows=(3,6,12,24)) -> pd.DataFrame:
    out = df.copy()
    out["ret1"] = np.log(out["close"]).diff()
    for w in windows:
        out[f"ret_{w}"] = out["ret1"].rolling(w).sum()
        out[f"vol_{w}"] = out["ret1"].rolling(w).std()
    out["ema_5"] = out["close"].ewm(span=5, adjust=False).mean()
    out["ema_14"] = out["close"].ewm(span=14, adjust=False).mean()
    out["ema_cross"] = (out["ema_5"] > out["ema_14"]).astype(int)
    out["range_rel"] = (out["high"] - out["low"]) / out["close"]
    out["vol_z"] = (out["volume"] - out["volume"].rolling(24).mean()) / (out["volume"].rolling(24).std() + 1e-9)
    return out.dropna()
