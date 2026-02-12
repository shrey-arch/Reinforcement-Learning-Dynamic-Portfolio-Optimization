# src/data_loader.py
import yfinance as yf # type: ignore
import pandas as pd
import datetime as dt
import os

# Use a more direct and reliable path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)

def download_etf_adj_close(tickers, start="2005-01-01", end=None, save_csv=True):
    """
    Downloads adjusted close prices for tickers using yfinance.
    Returns a DataFrame (index = Date, columns = tickers).
    """
    if end is None:
        end = dt.date.today().isoformat()
    print(f"Downloading {tickers} from {start} to {end} ...")
    df = yf.download(tickers, start=start, end=end, auto_adjust=False)["Adj Close"]
    
    # If a single ticker, ensure df is a DataFrame
    if isinstance(df, pd.Series):
        df = df.to_frame(name=tickers[0])
        
    df = df.sort_index()
    if save_csv:
        out_path = os.path.join(DATA_DIR, "raw_etf_prices.csv")
        df.to_csv(out_path)
        print(f"Saved raw CSV to: {out_path}")
    return df

if __name__ == "__main__":
    tickers = ["SPY", "TLT", "QQQ", "GLD"]
    df = download_etf_adj_close(tickers, start="2005-01-01")
    print("\n")
    print(df.tail())
    print("Shape:", df.shape)