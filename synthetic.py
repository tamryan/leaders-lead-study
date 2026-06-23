"""Synthetic market-data generator for the methodology notebook.

Produces a fake mid-cap-like universe of daily OHLC bars with the structure the
leadership strategy depends on:
  - a regime-switching MARKET factor (bull/bear),
  - persistent SECTOR factors (so sectors lead and lag in waves),
  - per-stock beta + idiosyncratic noise,
  - a subset of "leader" names that trend hard in bull regimes (the right tail),
  - rare gap-crashes (the left tail / event risk),
  - intraday HIGH/LOW range scaled by each stock's volatility (so ADR varies).

NONE of this is real data. It exists so others can run the full pipeline end to
end and stress-test the logic without any proprietary inputs. Deterministic given
`seed`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SECTORS = ["Tech", "Health", "Financials", "Energy", "Materials",
           "Industrials", "Staples", "Discretionary"]


def generate_universe(n_stocks: int = 300, periods: int = 6000, seed: int = 7,
                      start: str = "2000-01-03") -> pd.DataFrame:
    """Return long-format daily OHLC: columns [date, stock_id, sector, open, high, low, close]."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=periods)
    T = len(dates)

    # --- market factor: 2-state (bull/bear) Markov regime ---
    bull = np.ones(T, dtype=bool)
    p_stay = {True: 0.991, False: 0.985}  # persistent regimes
    for t in range(1, T):
        bull[t] = bull[t - 1] if rng.random() < p_stay[bull[t - 1]] else (not bull[t - 1])
    mkt_mu = np.where(bull, 0.0005, -0.0007)
    mkt_sig = np.where(bull, 0.008, 0.016)
    mkt = rng.normal(mkt_mu, mkt_sig)

    # --- sector factors: AR(1) drift, each on its own cycle ---
    n_sec = len(SECTORS)
    sec = np.zeros((T, n_sec))
    sdrift = np.zeros(n_sec)
    for t in range(1, T):
        sdrift = 0.97 * sdrift + rng.normal(0, 0.0004, n_sec)
        sec[t] = sdrift + rng.normal(0, 0.006, n_sec)

    # --- stocks ---
    stock_sec = rng.integers(0, n_sec, n_stocks)
    beta = rng.uniform(0.6, 1.8, n_stocks)
    sec_load = rng.uniform(0.4, 1.2, n_stocks)
    idio_sig = rng.uniform(0.012, 0.045, n_stocks)         # spread of "ADR" across names
    is_leader = rng.random(n_stocks) < 0.18                 # ~18% can trend hard
    base_px = rng.uniform(8, 80, n_stocks)

    frames = []
    for i in range(n_stocks):
        # idiosyncratic trend "streaks" for leaders (extra drift in bull tape)
        streak = np.zeros(T)
        if is_leader[i]:
            on = False
            for t in range(T):
                if not on and bull[t] and rng.random() < 0.004:
                    on = True
                elif on and (not bull[t] or rng.random() < 0.012):
                    on = False
                streak[t] = rng.uniform(0.0015, 0.004) if on else 0.0
        ret = (beta[i] * mkt + sec_load[i] * sec[:, stock_sec[i]]
               + rng.normal(0, idio_sig[i], T) + streak)
        # rare gap-crashes (left tail / event risk)
        crashes = rng.random(T) < 0.0006
        ret[crashes] += rng.uniform(-0.55, -0.30, crashes.sum())
        close = base_px[i] * np.exp(np.cumsum(ret))
        # intraday range scaled by the stock's vol -> drives ADR
        rng_frac = np.abs(rng.normal(0, idio_sig[i] * 1.6, T)) + 0.002
        high = close * (1 + rng_frac / 2)
        low = close * (1 - rng_frac / 2)
        openp = (high + low) / 2
        frames.append(pd.DataFrame({
            "date": dates, "stock_id": f"SYN_{i:04d}", "sector": SECTORS[stock_sec[i]],
            "open": openp, "high": high, "low": low, "close": close,
        }))
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    df = generate_universe()
    print(df.shape, df["stock_id"].nunique(), "stocks,", df["sector"].nunique(), "sectors")
    print(df.head())
