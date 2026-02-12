# src/data_cleaner.py
import pandas as pd
import os

# Use a direct path from the project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw_etf_prices.csv")
CLEAN_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "clean_etf_prices.csv")

def clean_and_reindex_data(input_path, output_path=None):
    """
    Loads raw ETF data, re-indexes to a full business day calendar,
    and fills missing values.
    """
    print(f"Reading raw data from: {input_path}")
    df = pd.read_csv(input_path, index_col=0, parse_dates=True)

    # 1. Generate a full business day index
    full_date_range = pd.date_range(start=df.index.min(), end=df.index.max(), freq='B')

    # 2. Reindex the DataFrame to the full date range
    df = df.reindex(full_date_range)

    # 3. Handle missing values
    print("Filling missing values with forward-fill (ffill)...")
    df = df.ffill()

    # Drop any remaining NaNs at the very beginning (if any)
    df = df.dropna()

    print(f"Cleaned data shape: {df.shape}")

    if output_path:
        df.to_csv(output_path)
        print(f"Saved cleaned CSV to: {output_path}")

    return df

if __name__ == "__main__":
    df_clean = clean_and_reindex_data(RAW_DATA_PATH, CLEAN_DATA_PATH)
    print("\nCleaned DataFrame Info:")
    df_clean.info()
    print("\nCleaned DataFrame head:")
    print(df_clean.head())
    print("\nCleaned DataFrame tail:")
    print(df_clean.tail())