"""
train.py
--------
End-to-end training pipeline:
  1. Load data + engineer features
  2. Train/test split (chronological, no shuffling -> no lookahead bias)
  3. Scale features
  4. Train an LSTM model (primary) and a Random Forest (baseline)
  5. Evaluate both with RMSE / MAE / MAPE / R2
  6. Save trained models + scalers + evaluation plot
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from data_preprocessing import (
    load_data,
    add_technical_indicators,
    train_test_split_by_date,
    scale_features,
    create_sequences,
    FEATURE_COLUMNS,
)
from lstm_model import build_lstm_model
from visualize import plot_predictions, plot_training_history

ROOT = Path(__file__).resolve().parent.parent
DATA_DEFAULT = ROOT / "data" / "nepse_data.csv"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"


def evaluate(y_true, y_pred, label):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    print(f"\n[{label}] RMSE: {rmse:.3f} | MAE: {mae:.3f} | MAPE: {mape:.2f}% | R2: {r2:.4f}")
    return {"rmse": float(rmse), "mae": float(mae), "mape": float(mape), "r2": float(r2)}


def main(csv_path: str, window_size: int, epochs: int, batch_size: int):
    MODELS_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)

    print(f"Loading data from: {csv_path}")
    df = load_data(csv_path)
    df = add_technical_indicators(df)
    print(f"Data after feature engineering: {df.shape[0]} rows, {df.shape[1]} columns")

    train_df, test_df = train_test_split_by_date(df, test_ratio=0.15)
    print(f"Train rows: {len(train_df)} | Test rows: {len(test_df)}")

    (train_features, test_features, train_target, test_target,
     feature_scaler, target_scaler) = scale_features(train_df, test_df)

    # ---------- LSTM ----------
    X_train, y_train = create_sequences(train_features, train_target, window_size)
    X_test, y_test = create_sequences(test_features, test_target, window_size)
    print(f"LSTM input shapes -> X_train: {X_train.shape}, X_test: {X_test.shape}")

    model = build_lstm_model(input_shape=(X_train.shape[1], X_train.shape[2]))
    model.summary()

    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
        shuffle=False,
    )

    lstm_pred_scaled = model.predict(X_test, verbose=0)
    lstm_pred = target_scaler.inverse_transform(lstm_pred_scaled).flatten()
    y_test_actual = target_scaler.inverse_transform(y_test).flatten()

    lstm_metrics = evaluate(y_test_actual, lstm_pred, "LSTM")

    # ---------- Random Forest baseline (flattened window as features) ----------
    X_train_rf = X_train.reshape(X_train.shape[0], -1)
    X_test_rf = X_test.reshape(X_test.shape[0], -1)

    rf = RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)
    rf.fit(X_train_rf, y_train.ravel())
    rf_pred_scaled = rf.predict(X_test_rf).reshape(-1, 1)
    rf_pred = target_scaler.inverse_transform(rf_pred_scaled).flatten()

    rf_metrics = evaluate(y_test_actual, rf_pred, "Random Forest")

    # ---------- Save everything ----------
    model.save(MODELS_DIR / "lstm_model.keras")
    joblib.dump(rf, MODELS_DIR / "random_forest_model.pkl")
    joblib.dump(feature_scaler, MODELS_DIR / "feature_scaler.pkl")
    joblib.dump(target_scaler, MODELS_DIR / "target_scaler.pkl")

    metrics = {"LSTM": lstm_metrics, "RandomForest": rf_metrics, "window_size": window_size}
    with open(OUTPUTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    test_dates = test_df["Date"].iloc[window_size:].reset_index(drop=True)
    plot_predictions(test_dates, y_test_actual, lstm_pred, rf_pred,
                      save_path=OUTPUTS_DIR / "prediction_comparison.png")
    plot_training_history(history, save_path=OUTPUTS_DIR / "lstm_training_history.png")

    results_df = pd.DataFrame({
        "Date": test_dates,
        "Actual_Close": y_test_actual,
        "LSTM_Predicted": lstm_pred,
        "RandomForest_Predicted": rf_pred,
    })
    results_df.to_csv(OUTPUTS_DIR / "predictions.csv", index=False)

    print("\nSaved:")
    print(f"  - {MODELS_DIR / 'lstm_model.keras'}")
    print(f"  - {MODELS_DIR / 'random_forest_model.pkl'}")
    print(f"  - {OUTPUTS_DIR / 'metrics.json'}")
    print(f"  - {OUTPUTS_DIR / 'predictions.csv'}")
    print(f"  - {OUTPUTS_DIR / 'prediction_comparison.png'}")
    print(f"  - {OUTPUTS_DIR / 'lstm_training_history.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NEPSE stock price prediction models")
    parser.add_argument("--csv", type=str, default=str(DATA_DEFAULT), help="Path to input OHLCV CSV")
    parser.add_argument("--window", type=int, default=30, help="Sliding window size (days)")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs for LSTM")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for LSTM")
    args = parser.parse_args()

    main(args.csv, args.window, args.epochs, args.batch_size)
