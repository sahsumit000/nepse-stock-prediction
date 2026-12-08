"""
visualize.py
------------
Plotting helpers for model evaluation and reporting.
"""

import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt


def plot_predictions(dates, actual, lstm_pred, rf_pred, save_path):
    plt.figure(figsize=(14, 6))
    plt.plot(dates, actual, label="Actual Close Price", color="black", linewidth=1.5)
    plt.plot(dates, lstm_pred, label="LSTM Predicted", color="#2563eb", linewidth=1.2)
    plt.plot(dates, rf_pred, label="Random Forest Predicted", color="#f97316", linewidth=1.2, alpha=0.8)
    plt.title("NEPSE Stock Price Prediction: Actual vs Predicted")
    plt.xlabel("Date")
    plt.ylabel("Closing Price (NPR)")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.grid(alpha=0.3)
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_training_history(history, save_path):
    plt.figure(figsize=(10, 5))
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("LSTM Training History (Loss)")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error (scaled)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
