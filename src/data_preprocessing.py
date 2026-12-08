"""
data_preprocessing.py
----------------------
Loads raw OHLCV data, engineers technical-indicator features, and prepares
scaled train/test splits + sliding windows for the LSTM model.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    required = {"Date", "Open", "High", "Low", "Close", "Volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")
    return df


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Adds common technical indicators used in stock prediction studies."""
    df = df.copy()

    # Simple & exponential moving averages
    df["SMA_7"] = df["Close"].rolling(window=7).mean()
    df["SMA_21"] = df["Close"].rolling(window=21).mean()
    df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
    df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()

    # MACD
    df["MACD"] = df["EMA_12"] - df["EMA_26"]
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # RSI (14-day)
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI_14"] = 100 - (100 / (1 + rs))

    # Bollinger Bands (20-day, 2 std)
    sma_20 = df["Close"].rolling(window=20).mean()
    std_20 = df["Close"].rolling(window=20).std()
    df["BB_upper"] = sma_20 + 2 * std_20
    df["BB_lower"] = sma_20 - 2 * std_20

    # Daily return & volatility
    df["Daily_Return"] = df["Close"].pct_change()
    df["Volatility_7"] = df["Daily_Return"].rolling(window=7).std()

    # Lagged closes (previous days' prices as features)
    for lag in (1, 2, 3, 5):
        df[f"Close_lag_{lag}"] = df["Close"].shift(lag)

    df = df.dropna().reset_index(drop=True)
    return df


FEATURE_COLUMNS = [
    "Open", "High", "Low", "Close", "Volume",
    "SMA_7", "SMA_21", "EMA_12", "EMA_26",
    "MACD", "MACD_signal", "RSI_14",
    "BB_upper", "BB_lower", "Daily_Return", "Volatility_7",
    "Close_lag_1", "Close_lag_2", "Close_lag_3", "Close_lag_5",
]

TARGET_COLUMN = "Close"


def train_test_split_by_date(df: pd.DataFrame, test_ratio: float = 0.15):
    split_idx = int(len(df) * (1 - test_ratio))
    return df.iloc[:split_idx].reset_index(drop=True), df.iloc[split_idx:].reset_index(drop=True)


def scale_features(train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols=FEATURE_COLUMNS):
    """Fit scalers ONLY on train data to avoid lookahead bias, then transform both."""
    feature_scaler = MinMaxScaler(feature_range=(0, 1))
    target_scaler = MinMaxScaler(feature_range=(0, 1))

    train_features = feature_scaler.fit_transform(train_df[feature_cols])
    test_features = feature_scaler.transform(test_df[feature_cols])

    train_target = target_scaler.fit_transform(train_df[[TARGET_COLUMN]])
    test_target = target_scaler.transform(test_df[[TARGET_COLUMN]])

    return train_features, test_features, train_target, test_target, feature_scaler, target_scaler


def create_sequences(features: np.ndarray, target: np.ndarray, window_size: int = 30):
    """Builds sliding-window sequences for LSTM input: X=[t-window..t-1] -> y=[t]"""
    X, y = [], []
    for i in range(window_size, len(features)):
        X.append(features[i - window_size:i])
        y.append(target[i])
    return np.array(X), np.array(y)
