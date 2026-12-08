"""
generate_sample_data.py
-----------------------
Generates a realistic SYNTHETIC daily OHLCV dataset that mimics a NEPSE-listed
stock (e.g. NABIL, NICA, NLIC) so the full pipeline can be run end-to-end
without needing a real download first.

Replace data/nepse_data.csv with a REAL export from NEPSE / Sharesansar /
Merolagani (same column names) to use real data. See README.md for details.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_synthetic_nepse_data(
    symbol: str = "NABIL",
    start_date: str = "2018-01-01",
    end_date: str = "2025-12-31",
    start_price: float = 700.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic daily OHLCV data with realistic-ish NEPSE dynamics.

    NEPSE trades Sun-Thu (closed Fri/Sat), so we simulate that trading week.
    """
    rng = np.random.default_rng(seed)

    all_days = pd.date_range(start=start_date, end=end_date, freq="D")
    # NEPSE trading days: Sunday(6) - Thursday(3), closed Friday(4) & Saturday(5)
    trading_days = all_days[~all_days.weekday.isin([4, 5])]

    n = len(trading_days)

    # Simulate log-returns with a slow-moving drift + volatility clustering
    # (GARCH-like) to look like real market microstructure.
    drift = 0.0002
    base_vol = 0.014
    returns = np.zeros(n)
    vol = base_vol
    for i in range(n):
        vol = 0.95 * vol + 0.05 * base_vol + rng.normal(0, 0.0008)
        vol = max(vol, 0.004)
        # occasional shocks (circuit-breaker-like jumps, common in NEPSE)
        shock = rng.normal(0, 1) if rng.random() > 0.02 else rng.normal(0, 4)
        returns[i] = drift + vol * shock

    # add a few macro regime shifts (bull/bear cycles)
    regime_points = sorted(rng.choice(n, size=6, replace=False))
    for rp in regime_points:
        returns[rp:] += rng.normal(0, 0.00025)

    close = start_price * np.exp(np.cumsum(returns))

    # Build OHLV from close using intraday noise
    open_ = close * (1 + rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, n)))
    volume = rng.integers(20_000, 500_000, n).astype(float)
    # volume spikes correlate with abs return
    volume *= (1 + 3 * np.abs(returns))

    df = pd.DataFrame(
        {
            "Date": trading_days,
            "Symbol": symbol,
            "Open": open_.round(2),
            "High": high.round(2),
            "Low": low.round(2),
            "Close": close.round(2),
            "Volume": volume.round(0).astype(int),
        }
    )
    return df


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(exist_ok=True)
    df = generate_synthetic_nepse_data()
    out_path = out_dir / "nepse_data.csv"
    df.to_csv(out_path, index=False)
    print(f"Synthetic NEPSE-style data written to: {out_path}")
    print(df.head())
    print(f"Rows: {len(df)}")
