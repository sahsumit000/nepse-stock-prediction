"""
predict.py
----------
Loads the saved LSTM model + scalers and predicts the NEXT trading day's
closing price given the most recent `window_size` days of data.

Usage:
    python src/predict.py --csv data/nepse_data.csv
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
from tensorflow.keras.models import load_model

from data_preprocessing import load_data, add_technical_indicators, FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


def predict_next_day(csv_path: str, window_size: int = 30):
    model = load_model(MODELS_DIR / "lstm_model.keras")
    feature_scaler = joblib.load(MODELS_DIR / "feature_scaler.pkl")
    target_scaler = joblib.load(MODELS_DIR / "target_scaler.pkl")

    df = load_data(csv_path)
    df = add_technical_indicators(df)

    last_window = df[FEATURE_COLUMNS].tail(window_size)
    if len(last_window) < window_size:
        raise ValueError(f"Need at least {window_size} rows of data after feature engineering.")

    scaled_window = feature_scaler.transform(last_window)
    X = np.expand_dims(scaled_window, axis=0)  # (1, window_size, n_features)

    pred_scaled = model.predict(X, verbose=0)
    pred_price = target_scaler.inverse_transform(pred_scaled).flatten()[0]

    last_actual_close = df["Close"].iloc[-1]
    last_date = df["Date"].iloc[-1]

    print(f"Last known date:  {last_date.date()}")
    print(f"Last known close: NPR {last_actual_close:.2f}")
    print(f"Predicted NEXT trading day's close: NPR {pred_price:.2f}")
    change_pct = (pred_price - last_actual_close) / last_actual_close * 100
    direction = "UP" if change_pct > 0 else "DOWN"
    print(f"Predicted change: {change_pct:+.2f}% ({direction})")

    return pred_price


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict next-day NEPSE closing price")
    parser.add_argument("--csv", type=str, default=str(ROOT / "data" / "nepse_data.csv"))
    parser.add_argument("--window", type=int, default=30)
    args = parser.parse_args()
    predict_next_day(args.csv, args.window)
