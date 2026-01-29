import numpy as np
import pandas as pd

def backtest_threshold(prob: pd.Series, close: pd.Series, thr=0.6, fee=0.001, step_per_year=24*365):
    prob = prob.sort_index()
    close = close.loc[prob.index]
    signal = (prob > thr).astype(int)
    ret_next = np.log(close).diff().shift(-1).fillna(0.0)
    strat = signal * (ret_next - fee)
    sharpe = strat.mean() / (strat.std() + 1e-9) * np.sqrt(step_per_year)
    cumret = (1 + strat).cumprod().iloc[-1] - 1
    return strat, {"sharpe": float(sharpe), "cumret": float(cumret)}
