# crypto-signals — Comprar / No comprar (BTCUSDT 1h)

Proyecto end-to-end para señal **COMPRAR / NO COMPRAR** en velas **1h** con datos de **Binance**.
Incluye: ingesta, features, etiquetado por retorno futuro, validación temporal, baseline de Logistic Regression y backtest simple por umbral (Sharpe).

## Uso rápido
```bash
pip install -e .[dev]
pre-commit install
python -m crypto_signals.cli --config src/crypto_signals/config.yaml
```
