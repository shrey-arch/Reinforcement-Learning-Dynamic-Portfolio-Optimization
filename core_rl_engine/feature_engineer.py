# src/feature_engineer.py
import pandas as pd
import os
import ta

# Use a direct path from the project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "clean_etf_prices.csv")
FEATURES_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "features_etf_data.csv")

def engineer_features(input_path, output_path=None):
    """
    Loads cleaned ETF data and engineers new features for the RL agent.
    Features include daily returns, volatility, and moving averages.
    """
    print(f"Reading cleaned data from: {input_path}")
    df = pd.read_csv(input_path, index_col=0, parse_dates=True)

    # 1. Calculate Daily Returns
    print("Calculating daily returns...")
    returns = df.pct_change().dropna()
    returns.columns = [f"{col}_returns" for col in returns.columns]

    # 2. Calculate Volatility (rolling standard deviation of returns)
    print("Calculating volatility (21-day rolling standard deviation)...")
    volatility = returns.rolling(window=21).std().dropna()
    volatility.columns = [f"{col.split('_')[0]}_volatility" for col in volatility.columns]

    # 3. Calculate Moving Averages (20-day and 50-day)
    print("Calculating moving averages...")
    df_ma = pd.DataFrame(index=df.index)
    for col in df.columns:
        df_ma[f"{col}_MA20"] = df[col].rolling(window=20).mean()
        df_ma[f"{col}_MA50"] = df[col].rolling(window=50).mean()

    # 4. Combine all features into a single DataFrame
    print("Combining all features...")
    features_df = pd.concat([df, returns, volatility, df_ma], axis=1)

    # 5. Drop rows with NaNs (due to rolling windows)
    features_df = features_df.dropna()

    # Save to CSV
    if output_path:
        features_df.to_csv(output_path)
        print(f"Saved feature-rich data to: {output_path}")

    return features_df

if __name__ == "__main__":
    feature_df = engineer_features(CLEAN_DATA_PATH, FEATURES_DATA_PATH)
    print("\nFeature DataFrame Info:")
    feature_df.info()
    print("\nFeature DataFrame head:")
    print(feature_df.head())
    print("\nFinal data shape:", feature_df.shape)