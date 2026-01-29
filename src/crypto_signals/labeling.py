import numpy as np
import pandas as pd

def make_binary_label(df: pd.DataFrame, horizon=24, cost=0.001, tau=0.0005) -> pd.Series:
    future = np.log(df["close"].shift(-horizon)) - np.log(df["close"])
    y = ((future - cost) >= tau).astype(int)
    return y
