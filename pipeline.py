"""The leadership pipeline, written generically so it runs on ANY long-format daily
OHLC table with columns [date, stock_id, sector, open, high, low, close].

This is the exact logic described in the white paper — regime, sector momentum,
leader detection, and the 21-EMA trailing exit — factored out so the methodology
notebook can run it on synthetic data and readers can stress-test every step.
It is intentionally readable over fast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- regime
def build_index(df: pd.DataFrame) -> pd.Series:
    """Equal-weight total-return-style index from constituent daily close returns."""
    px = df.pivot_table(index="date", columns="stock_id", values="close").sort_index()
    return (px.pct_change().mean(axis=1).fillna(0) + 1).cumprod() * 100.0


def regime_flags(level: np.ndarray, near=0.05, sma_short=50, sma_long=200, confirm=10) -> np.ndarray:
    """'Good market' = within `near` of 52wk high AND above the 50- & 200-day MAs,
    then debounced so it only flips after holding `confirm` days. Causal."""
    s = pd.Series(np.asarray(level, dtype=float))
    hi = s.rolling(252, min_periods=1).max()
    cond = (s >= hi * (1 - near)) & (s > s.rolling(sma_short).mean()) & (s > s.rolling(sma_long).mean())
    raw = cond.fillna(False).to_numpy()
    out = np.empty(len(raw), bool)
    state, opp = bool(raw[0]), 0
    for i, r in enumerate(raw):
        if bool(r) == state:
            opp = 0
        else:
            opp += 1
            if opp >= confirm:
                state, opp = bool(r), 0
        out[i] = state
    return out


def good_runs(good: np.ndarray, dates) -> list:
    """Contiguous confirmed-good stretches as (run_id, start_date, end_date). Each run is a
    'regime episode'; leaders are only entered INSIDE one, so there is no look-ahead (the
    debounce confirmation must already be in effect on the entry day)."""
    dates = pd.DatetimeIndex(dates)
    runs, in_run, s = [], False, 0
    for i, g in enumerate(good):
        if g and not in_run:
            in_run, s = True, i
        elif not g and in_run:
            runs.append((len(runs) + 1, dates[s], dates[i - 1])); in_run = False
    if in_run:
        runs.append((len(runs) + 1, dates[s], dates[len(good) - 1]))
    return runs


# ---------------------------------------------------------------- sectors
def sector_momentum_top(df: pd.DataFrame, runs, lookback=63, top_n=5) -> dict:
    """Per good-run, the top_n sectors by trailing-`lookback` equal-weight member return,
    ranked as of the run's START date (causal). Keyed by run_id."""
    px = df.pivot_table(index="date", columns="stock_id", values="close").sort_index()
    sec = df.drop_duplicates("stock_id").set_index("stock_id")["sector"]
    dates = px.index
    out = {}
    for run_id, start, _end in runs:
        i = int(dates.searchsorted(start))
        if i - lookback < 0 or i >= len(dates):
            continue
        ret = px.iloc[i] / px.iloc[i - lookback] - 1
        ranked = ret.groupby(sec).mean().sort_values(ascending=False)
        out[run_id] = set(ranked.head(top_n).index)
    return out


# ---------------------------------------------------------------- leaders
def detect_leaders(df: pd.DataFrame, runs, top_sectors: dict, adr_min=4.0,
                   hi_window=252, price_floor=5.0) -> pd.DataFrame:
    """First new-52wk-high day (ADR>=adr_min, price>=floor) WHILE a confirmed regime is in
    effect — i.e. inside a good-run — for stocks in that run's top sectors. One row per
    (run, stock). Causal: entries occur only on confirmed-good days, never in anticipation."""
    rows = []
    for sid, g in df.sort_values("date").groupby("stock_id"):
        g = g.reset_index(drop=True)
        close = g["close"].to_numpy()
        sector = g["sector"].iloc[0]
        prior_max = pd.Series(close).shift(1).rolling(hi_window, min_periods=200).max().to_numpy()
        new_high = close > prior_max
        adr = ((g["high"] / g["low"] - 1).rolling(20, min_periods=15).mean() * 100).to_numpy()
        gdates = pd.DatetimeIndex(g["date"])
        elig = new_high & (adr >= adr_min) & (close >= price_floor)
        for run_id, start, end in runs:
            if sector not in top_sectors.get(run_id, set()):
                continue
            m = elig & (gdates >= start) & (gdates <= end)
            if m.any():
                j = int(np.argmax(m))
                rows.append({"entry_date": gdates[j], "stock_id": sid, "sector": sector})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- trades
def simulate_trades(df: pd.DataFrame, leaders: pd.DataFrame, ema_span=21, consec=2) -> pd.DataFrame:
    """Enter at the breakout close; exit on `consec` consecutive closes below the EMA."""
    g_by = {sid: g.sort_values("date").reset_index(drop=True) for sid, g in df.groupby("stock_id")}
    rows = []
    for t in leaders.itertuples(index=False):
        g = g_by.get(t.stock_id)
        if g is None:
            continue
        close = g["close"].to_numpy()
        dts = pd.DatetimeIndex(g["date"])
        ema = pd.Series(close).ewm(span=ema_span, adjust=False).mean().to_numpy()
        below = close < ema
        trig = below.copy()
        for k in range(1, consec):
            trig[k:] &= below[:-k]
        trig[: consec - 1] = False
        i = int(dts.searchsorted(t.entry_date))
        if i >= len(close):
            continue
        post = np.where(trig[i + 1:])[0]
        xi = i + 1 + int(post[0]) if len(post) else len(close) - 1
        rows.append({
            "sector": t.sector, "stock_id": t.stock_id,
            "entry_date": dts[i], "exit_date": dts[xi],
            "return_pct": round((close[xi] / close[i] - 1) * 100, 1),
            "hold_days": int((dts[xi] - dts[i]).days),
            "exit_reason": "ema_trail" if len(post) else "open",
        })
    return pd.DataFrame(rows)


def summary(trades: pd.DataFrame) -> dict:
    r = trades["return_pct"]
    wins, losses = r[r > 0], r[r <= 0]
    return {"trades": len(r), "win_rate_%": round((r > 0).mean() * 100, 0),
            "avg_%": round(r.mean(), 1), "median_%": round(r.median(), 1),
            "avg_win_%": round(wins.mean(), 1), "avg_loss_%": round(losses.mean(), 1)}
