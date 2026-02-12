# src/data_splitter.py
import pandas as pd
import os

# Use a direct path from the project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "features_etf_data.csv")
TRAIN_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "train_data.csv")
TEST_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "test_data.csv")

def split_data(input_path, test_split_date="2020-01-01"):
    """
    Loads the feature-rich data and splits it into training and testing sets.
    Uses a chronological split to prevent data leakage.
    """
    print(f"Reading features data from: {input_path}")
    df = pd.read_csv(input_path, index_col=0, parse_dates=True)

    # Chronological split
    train_data = df.loc[df.index < test_split_date]
    test_data = df.loc[df.index >= test_split_date]

    print(f"Splitting data on: {test_split_date}")
    print(f"Training data shape: {train_data.shape}")
    print(f"Testing data shape: {test_data.shape}")

    # Save the splits to CSV files
    train_data.to_csv(TRAIN_DATA_PATH)
    test_data.to_csv(TEST_DATA_PATH)
    print(f"Saved training data to: {TRAIN_DATA_PATH}")
    print(f"Saved testing data to: {TEST_DATA_PATH}")

    return train_data, test_data

if __name__ == "__main__":
    train_df, test_df = split_data(FEATURES_DATA_PATH)