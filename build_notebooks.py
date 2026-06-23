"""Assemble the two reproducibility notebooks from cell sources (nbformat v4)."""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent


def md(s):
    return ("md", s.strip("\n"))


def code(s):
    return ("code", s.strip("\n"))


NB1 = [
    md("""
# Leadership Strategy: Methodology (Synthetic Data)

This notebook runs the **entire** leadership pipeline end to end (*market regime →
leading sectors → leaders → 21-EMA trailing exit*) on **synthetic data**, so anyone
can read the code, run it, and stress-test the parameters **without any proprietary
data**.

- The pipeline logic lives in **`pipeline.py`**; the fake-data generator in **`synthetic.py`**; open both.
- The numbers here are **synthetic and illustrative**. The *real* findings (and the tail
  that drives them) are in **`02_tail_analysis.ipynb`** and the white paper.
"""),
    code("""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import synthetic, pipeline

df = synthetic.generate_universe(n_stocks=300, periods=6000, seed=7)
print(df.shape[0], "rows |", df.stock_id.nunique(), "stocks |", df.sector.nunique(), "sectors")
df.head()
"""),
    md("## 1. The market regime\n\n'Good market' = index within 5% of its 52-week high **and** above its 50- & 200-day MAs, debounced 10 days. Causal; uses only past data."),
    code("""
idx = pipeline.build_index(df)
good = pipeline.regime_flags(idx.to_numpy())
print(f"good-market days: {good.mean()*100:.0f}%")

d = idx.index.to_numpy()
fig, ax = plt.subplots(figsize=(13, 4))
ax.semilogy(idx.index, idx.values, lw=0.8, color="black")
i = 0
while i < len(good):
    if good[i]:
        j = i
        while j < len(good) and good[j]:
            j += 1
        ax.axvspan(d[i], d[j - 1], color="#2e8b57", alpha=0.18, lw=0)
        i = j
    else:
        i += 1
ax.set_title("Synthetic mid-cap index: good-market regimes shaded")
plt.show()
"""),
    md("## 2. Leading sectors\n\nFor each confirmed-regime episode, rank sectors by trailing 3-month return (as of the regime's onset); keep the top 5."),
    code("""
runs = pipeline.good_runs(good, idx.index)
top = pipeline.sector_momentum_top(df, runs, lookback=63, top_n=5)
print(len(runs), "confirmed-regime episodes")
for run_id, start, end in runs[:4]:
    print(" ", start.date(), "->", end.date(), "| top-5:", sorted(top.get(run_id, [])))
"""),
    md("## 3–4. Leaders, then trades\n\nLeaders = new 52-week highs with ADR ≥ 4% in the top sectors, entered only **while a confirmed regime is in effect** (never in anticipation of it, so there is no look-ahead). Exit: two consecutive closes below the 21-day EMA."),
    code("""
leaders = pipeline.detect_leaders(df, runs, top, adr_min=4.0)
trades = pipeline.simulate_trades(df, leaders)
print("leaders:", len(leaders), "| trades:", len(trades))
pipeline.summary(trades)
"""),
    md("## 5. The return profile (synthetic)\n\nEven on fake data the mechanics produce the leadership signature: most trades small, a few run far."),
    code("""
r = trades.return_pct
fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(r.clip(-60, 150), bins=60, color="#2e8b57", alpha=0.85)
ax.axvline(0, color="k", lw=1)
ax.set_title("Synthetic leader-trade returns (%)")
plt.show()
trades.nlargest(5, "return_pct")[["sector", "return_pct", "hold_days"]]
"""),
    md("## 6. Stress-test the knobs\n\nChange a parameter, re-run, see what moves. This is the point of shipping the code."),
    code("""
rows = []
for adr in [3, 4, 5, 6]:
    lds = pipeline.detect_leaders(df, runs, top, adr_min=adr)
    s = pipeline.summary(pipeline.simulate_trades(df, lds)); s["param"] = f"ADR>={adr}"; rows.append(s)
for tn in [3, 5, 8]:
    tp = pipeline.sector_momentum_top(df, runs, top_n=tn)
    lds = pipeline.detect_leaders(df, runs, tp, adr_min=4.0)
    s = pipeline.summary(pipeline.simulate_trades(df, lds)); s["param"] = f"top_{tn}_sectors"; rows.append(s)
pd.DataFrame(rows)[["param", "trades", "win_rate_%", "avg_%", "avg_win_%", "avg_loss_%"]]
"""),
    md("""
---
**Reminder:** these are *synthetic* numbers; they exist to show the method runs and
behaves sensibly under parameter changes. The real edge, and the tail that drives it,
are quantified on de-identified real trades in **`02_tail_analysis.ipynb`**.
"""),
]

NB2 = [
    md("""
# The Tail: Why a Few Winners Carry Leadership
### (De-identified real results)

This is the **centerpiece finding**: leadership pays through a **fat right tail**, not a
high hit rate. The dataset is the real leader trades with everything sensitive removed:
**no tickers, no dates, no prices**. Each row is one trade: an anonymized `stock_id`,
its sector, entry *year*, holding length, and return. You can re-run every statistic and
stress-test the result.
"""),
    code("""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from IPython.display import display

t = pd.read_parquet("trades_deidentified.parquet")
print(len(t), "trades |", t.stock_id.nunique(), "anonymized names")
print("columns:", list(t.columns))
t.head()
"""),
    md("## 1. The return distribution\n\nMedian below zero, mean well above it, strong positive skew and fat kurtosis: the fingerprint of a tail-driven strategy."),
    code("""
r = t.return_pct
print(f"mean {r.mean():.1f}% | median {r.median():.1f}% | win rate {100*(r>0).mean():.0f}%"
      f" | skew {stats.skew(r):.1f} | excess kurtosis {stats.kurtosis(r):.0f}")
fig, ax = plt.subplots(figsize=(11, 4))
ax.hist(r.clip(-60, 150), bins=80, color="#2e8b57", alpha=0.85)
ax.axvline(r.median(), color="k", ls="--", label=f"median {r.median():.1f}%")
ax.axvline(r.mean(), color="crimson", label=f"mean {r.mean():.1f}%")
ax.set_title("Per-trade returns (%), clipped at +150 for display; the tail runs further")
ax.legend(); plt.show()
"""),
    md("## 2. Top 10 winners vs. top 10 losers\n\nThe asymmetry is the whole story: winners are uncapped, losers are cut."),
    code("""
cols = ["stock_id", "sector", "entry_year", "hold_days", "return_pct"]
print("TOP 10 WINNERS"); display(t.nlargest(10, "return_pct")[cols].reset_index(drop=True))
print("TOP 10 LOSERS");  display(t.nsmallest(10, "return_pct")[cols].reset_index(drop=True))
print(f"biggest win {r.max():.0f}%  vs  biggest loss {r.min():.0f}%  "
      f"->  the top winner is {r.max()/abs(r.min()):.0f}x the worst loss")
"""),
    md("## 3. How concentrated the average is\n\nThis is a *study*, not a backtest, so concentration is shown through the return **distribution** (the percentile spread), not a cumulative-P&L sum. The mean sits far above the median because a few extreme winners pull it up: most trades are small, a handful are enormous."),
    code("""
g = t.sort_values("return_pct", ascending=False).reset_index(drop=True)  # ranked, reused below
pcts = [10, 25, 50, 75, 90, 95, 99]
print("return percentiles:")
for p in pcts:
    print(f"  {p:2d}th pctl: {np.percentile(r, p):+6.1f}%")
print(f"  max: {r.max():+.0f}%   |   mean {r.mean():+.1f}%  vs  median {r.median():+.1f}%")
print(f"  share of trades >= +50%: {(r>=50).mean()*100:.0f}%   |   >= +100%: {(r>=100).mean()*100:.1f}%")
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar([f"{p}th" for p in pcts], [np.percentile(r, p) for p in pcts], color="#2e8b57")
ax.axhline(0, color="k", lw=1); ax.set_ylabel("return (%)")
ax.set_title("Return percentiles: median below zero, mean lifted by a long right tail")
plt.show()
"""),
    md("## 4. Win rate vs. payoff\n\nYou are wrong more than half the time and still win, because the payoff is asymmetric."),
    code("""
wins, losses = r[r > 0], r[r <= 0]
print(f"win rate          : {100*(r>0).mean():.0f}%")
print(f"avg winner        : {wins.mean():+.1f}%")
print(f"avg loser         : {losses.mean():+.1f}%")
print(f"payoff ratio      : {wins.mean()/abs(losses.mean()):.1f} : 1   (avg win / avg loss)")
print(f"mean return/trade : {r.mean():+.1f}%")
"""),
    md("## 5. Stress tests for skeptics"),
    md("### 5a. Fragility to the tail: drop the top-N winners\n\nIf the edge is *only* a handful of moonshots, removing them should gut it. It thins, but doesn't vanish; the asymmetry is broad, not one lucky name."),
    code("""
for k in [0, 1, 3, 5, 10, 20]:
    sub = g.iloc[k:].return_pct
    print(f"drop top {k:2d} winners -> mean {sub.mean():5.1f}% | median {sub.median():5.1f}% | win {100*(sub>0).mean():.0f}%")
"""),
    md("### 5b. Is it one lucky path? Bootstrap the trades\n\nResample the trade set 5,000× with replacement; if the mean return's confidence interval sits well above zero, the edge isn't an artifact of sequencing."),
    code("""
rng = np.random.default_rng(0)
arr = r.to_numpy()
means = np.array([rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(5000)])
lo, hi = np.percentile(means, [2.5, 97.5])
print(f"bootstrap mean return/trade: {means.mean():.1f}%  (95% CI {lo:.1f}% to {hi:.1f}%)")
fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(means, bins=60, color="#2e8b57", alpha=0.85)
ax.axvline(0, color="k"); ax.set_title("Bootstrap distribution of mean return / trade (5,000 resamples)")
plt.show()
"""),
    md("### 5c. Cuts by sector and by holding length"),
    code("""
by_sec = t.groupby("sector").return_pct.agg(
    n="size", avg=lambda s: round(s.mean(), 1), win=lambda s: round((s > 0).mean() * 100, 0))
display(by_sec.sort_values("avg", ascending=False))

t["hold_bucket"] = pd.cut(t.hold_days, [0, 14, 30, 60, 120, 9999],
                          labels=["<2w", "2-4w", "1-2m", "2-4m", ">4m"])
display(t.groupby("hold_bucket", observed=True).return_pct.agg(
    n="size", avg=lambda s: round(s.mean(), 1), win=lambda s: round((s > 0).mean() * 100, 0)))
"""),
    md("## 6. Anatomy of the tail: gaps vs. trailed losses\n\nLosses are mostly small (the trail cuts them); the *deep* losses are overnight gaps no stop can catch. Winners, by contrast, barely draw down before they run."),
    code("""
L = t[t.return_pct <= 0]
deep = L[L.return_pct <= -30]
gap_deep = deep[deep.worst_1d <= -20]
print(f"losers: {len(L)} ({100*len(L)/len(t):.0f}% of trades) | avg {L.return_pct.mean():.1f}%")
print(f"  share of losses smaller than -15% : {100*(L.return_pct > -15).mean():.0f}%")
print(f"  losses worse than -30%            : {len(deep)} ({100*len(deep)/len(L):.0f}% of losers)")
print(f"    ...with a >=20% single-session gap-down: {len(gap_deep)} ({100*len(gap_deep)/max(1,len(deep)):.0f}%)")
W = t[t.return_pct > 0]
print(f"winners: deepest pre-peak drawdown {W.mae_prepeak.min():.0f}% | median {W.mae_prepeak.median():.0f}%")
print(f"  biggest winners (>=100%): worst pre-peak dip {W[W.return_pct>=100].mae_prepeak.min():.0f}%")
print("\\n-> deep losses arrive in one session (a stop can't catch them); winners work immediately.")
"""),
    md("""
---
### Takeaways
- The strategy is **wrong about 61% of the time** yet positive on average: the mean (about +6%)
  sits far above the median (a small loss) because a thin minority of names post very large gains.
- Dropping the very biggest winners thins the average but does not erase it; the asymmetry is
  **broad**, not one lucky name.
- The bootstrap interval sits above zero, so the average is not an artifact of trade ordering
  (read it as indicative: the trades are not fully independent).
- The deep losses are **single-session gap-downs** a stop cannot intercept, while the winners barely
  draw down before running. This is the mathematical shape behind leadership: **cut losers fast and
  let winners run**, the opposite of the instinct to take profits and hold laggards.

*Data is de-identified real results; method and synthetic reproduction in `01_methodology_synthetic.ipynb`.*
"""),
]


def build(cells, path):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if kind == "md" else nbf.v4.new_code_cell(s)
                for kind, s in cells]
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}}
    nbf.write(nb, str(path))
    print("wrote", path.name, f"({len(cells)} cells)")


if __name__ == "__main__":
    build(NB1, HERE / "01_methodology_synthetic.ipynb")
    build(NB2, HERE / "02_tail_analysis.ipynb")
