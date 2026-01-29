import argparse, yaml, numpy as np, pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from .io_binance import fetch_klines
from .features import make_features
from .labeling import make_binary_label
from .backtest import backtest_threshold

# en cli.py, arriba:
from xgboost import XGBClassifier

models = {
    "logreg": Pipeline([("scaler", StandardScaler()),
                        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
    "xgb": XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, random_state=42, tree_method="hist", eval_metric="logloss"
    ),
}

# loop CV (reemplaza el actual)
all_runs = {}
for name, mdl in models.items():
    prob_all, y_all = [], []
    tscv = TimeSeriesSplit(n_splits=5)
    for tr, te in tscv.split(feats):
        mdl.fit(feats.iloc[tr], y.iloc[tr])
        p = (mdl.predict_proba(feats.iloc[te])[:,1]
             if hasattr(mdl, "predict_proba")
             else mdl.predict(feats.iloc[te]))
        prob_all.append(pd.Series(p, index=feats.iloc[te].index))
        y_all.append(y.iloc[te])
    prob_all = pd.concat(prob_all).sort_index()
    y_all = pd.concat(y_all).sort_index()
    # buscar umbral por Sharpe
    best_thr, best_sh = 0.5, -1e9
    for thr in np.linspace(0.5, 0.8, 16):
        _, m = backtest_threshold(prob_all, df.loc[prob_all.index, "close"], thr=thr, fee=cost)
        if m["sharpe"] > best_sh:
            best_sh, best_thr = m["sharpe"], thr
    all_runs[name] = {"prob": prob_all, "thr": best_thr, "sh": best_sh}

print({k: (v["thr"], round(v["sh"],2)) for k,v in all_runs.items()})

# entrenar final con el mejor
best_name = max(all_runs, key=lambda k: all_runs[k]["sh"])
best_model = models[best_name].fit(feats, y)
proba_live = float(best_model.predict_proba(feats.iloc[[-1]])[:,1][0])
signal = "COMPRAR" if proba_live > all_runs[best_name]["thr"] else "NO COMPRAR"
print(f"[{best_name}] Live Prob={proba_live:.3f} | Señal={signal}")


def main():
    ap = argparse.ArgumentParser(description="crypto-signals — Comprar/No comprar")
    ap.add_argument("--config", default="src/crypto_signals/config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    df = fetch_klines(cfg["symbol"], cfg["interval"], cfg["start"])
    X = make_features(df)
    cost = cfg.get("cost_bps", 10) / 10000.0
    tau  = cfg.get("tau_bps", 5) / 10000.0
    y = make_binary_label(X, horizon=cfg["horizon"], cost=cost, tau=tau)

    data = X.join(y.rename("label")).dropna()
    y = data["label"].astype(int)
    feats = data.drop(columns=["open","high","low","close","volume","label"])

    tscv = TimeSeriesSplit(n_splits=5)
    prob_all, y_all = [], []
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])

    for tr, te in tscv.split(feats):
        pipe.fit(feats.iloc[tr], y.iloc[tr])
        p = pipe.predict_proba(feats.iloc[te])[:,1]
        prob_all.append(pd.Series(p, index=feats.iloc[te].index))
        y_all.append(y.iloc[te])

    prob_all = pd.concat(prob_all).sort_index()
    y_all = pd.concat(y_all).sort_index()

    best_thr, best_sh = 0.5, -1e9
    for thr in np.linspace(0.5, 0.8, 16):
        pnl, m = backtest_threshold(prob_all, df.loc[prob_all.index, "close"], thr=thr, fee=cost)
        if m["sharpe"] > best_sh:
            best_sh, best_thr = m["sharpe"], thr

    print(f"Umbral óptimo (CV): {best_thr:.2f} | Sharpe≈{best_sh:.2f}")

    pipe.fit(feats, y)
    proba_live = float(pipe.predict_proba(feats.iloc[[-1]])[:,1][0])
    signal = "COMPRAR" if proba_live > best_thr else "NO COMPRAR"
    print(f"Live — Prob={proba_live:.3f} | Señal={signal}")

if __name__ == "__main__":
    main()
