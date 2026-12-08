# Machine Learning-Based Stock Price Prediction for NEPSE

A complete, working ML project that predicts next-day closing prices for a
Nepal Stock Exchange (NEPSE)-listed stock using an **LSTM neural network**
(primary model) and a **Random Forest Regressor** (baseline for comparison).

## Project Structure

```
nepse-stock-prediction/
├── requirements.txt
├── README.md
├── data/
│   └── nepse_data.csv          # OHLCV data (synthetic sample included)
├── models/                     # Saved trained models + scalers (after training)
├── outputs/                    # Metrics, prediction CSV, and plots (after training)
└── src/
    ├── generate_sample_data.py # Creates synthetic NEPSE-style data (demo only)
    ├── data_preprocessing.py   # Loading, technical indicators, scaling, windowing
    ├── lstm_model.py           # LSTM architecture definition
    ├── train.py                # Full training + evaluation pipeline
    ├── predict.py               # Predict next trading day's close using saved model
    └── visualize.py            # Plotting helpers
```

## 1. Setup

```bash
pip install -r requirements.txt
```

## 2. Get Data

This repo ships with a **synthetic, NEPSE-like** dataset (`data/nepse_data.csv`)
so you can run the whole pipeline immediately as a demo. It is regenerated with:

```bash
python src/generate_sample_data.py
```

### Using REAL NEPSE data (recommended for your actual project submission)

Replace `data/nepse_data.csv` with real historical daily data for a NEPSE-listed
company. You can get this from:
- **NEPSE official site**: https://www.nepalstock.com
- **Sharesansar**: https://www.sharesansar.com (has downloadable historical data per symbol)
- **Merolagani**: https://merolagani.com (has downloadable historical data per symbol)

Your CSV just needs these columns (any extra columns are ignored):

| Date       | Open  | High  | Low   | Close | Volume |
|------------|-------|-------|-------|-------|--------|
| 2024-01-02 | 705.0 | 712.0 | 701.0 | 708.5 | 154210 |

## 3. Train

```bash
python src/train.py --csv data/nepse_data.csv --window 30 --epochs 40
```

This will:
1. Engineer features: SMA, EMA, MACD, RSI, Bollinger Bands, volatility, lagged closes
2. Chronologically split into train/test (no shuffling → avoids lookahead bias)
3. Scale features with `MinMaxScaler` (fit on train only)
4. Train an LSTM (64→32 units) and a Random Forest (300 trees) on the same windows
5. Evaluate both with RMSE, MAE, MAPE, and R²
6. Save models to `models/` and plots/metrics/predictions to `outputs/`

## 4. Predict the Next Trading Day

```bash
python src/predict.py --csv data/nepse_data.csv
```

## Results on the Included Synthetic Dataset (40 epochs)

| Model         | RMSE   | MAE    | MAPE   | R²     |
|---------------|--------|--------|--------|--------|
| LSTM          | ~59.7  | ~50.5  | ~6.5%  | ~0.75  |
| Random Forest | ~24.2  | ~18.7  | ~2.7%  | ~0.96  |

**Note:** These numbers are from synthetic data and will differ (usually the
LSTM improves relative to RF) once you plug in real NEPSE data with genuine
market patterns. Feel free to tune `--epochs`, `--window`, and the LSTM
architecture in `src/lstm_model.py`.

## Notes for Your Report

- **Why LSTM?** Stock prices are sequential/time-series data; LSTM can learn
  long-range temporal dependencies that simple regressors can't.
- **Why also Random Forest?** It's included as a strong, fast baseline —
  a common practice in stock-prediction literature to show the deep model
  earns its complexity.
- **Chronological split (not random shuffling)** is used deliberately: shuffling
  time-series data leaks future information into training and inflates results.
- **Limitations to mention:** stock prices are influenced by news, macroeconomic
  events, and market sentiment that pure price/technical-indicator models can't
  capture — a common and expected caveat for this type of project.
