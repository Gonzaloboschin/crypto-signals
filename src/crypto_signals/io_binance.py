import os
import pandas as pd
from binance.client import Client
from dotenv import load_dotenv

load_dotenv()

def fetch_klines(symbol="BTCUSDT", interval="1h", start_str="2 years ago UTC") -> pd.DataFrame:
    api_key = os.getenv("BINANCE_API_KEY", "")
    api_secret = os.getenv("BINANCE_API_SECRET", "")
    client = Client(api_key, api_secret)
    kl = client.get_historical_klines(symbol, interval, start_str)
    cols = ["open_time","open","high","low","close","volume",
            "close_time","qav","num_trades","taker_base","taker_quote","ignore"]
    df = pd.DataFrame(kl, columns=cols)
    if df.empty:
        raise RuntimeError("No se recibieron datos de klines.")
    df["time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    df = df.set_index("time")[["open","high","low","close","volume"]].astype(float)
    return df.sort_index()
