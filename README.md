# Reproducibility notebooks: "Leadership Persistence in U.S. Mid-Caps"

These two notebooks accompany the white paper (`leaders_lead_whitepaper.pdf` in this repo). They let
an outside reader inspect the method and re-run the headline results **without any proprietary data
leaving the building.**

| Notebook | Data | Purpose |
|---|---|---|
| `01_methodology_synthetic.ipynb` | **Synthetic** (generated on the fly) | Runs the full, causal pipeline (regime, leading sectors, leaders, 21-day moving-average trailing exit) on fabricated data, with parameter knobs to stress-test. Shows the method; the numbers are illustrative. |
| `02_tail_analysis.ipynb` | **De-identified real results** (`trades_deidentified.*`) | Reproduces the return distribution, the percentile concentration, the loss anatomy (gaps vs. trailed losses), and the robustness checks (drop-top-N, bootstrap). |

## The method, in one paragraph

A trading day is in a **confirmed strong regime** when the mid-cap index is within 5% of its 52-week
high, above its 50- and 200-day moving averages, and has held that state for ten consecutive days (a
backward-only debounce, so it is causal). Within each confirmed regime the **top five sectors** by
trailing three-month return are kept, and any stock in them making a **new 52-week high** is entered at
that day's close and trailed by a **21-day moving average** (exit on two consecutive closes below it).
Entries occur only while the regime is already confirmed, so there is no look-ahead. See the paper for
the full specification and results.

## Privacy posture

- **No raw market data ships.** The methodology notebook fabricates its own universe via `synthetic.py`
  (a regime-switching market, sector factors, trending "leaders," and rare gap-crashes). It is
  deterministic given a seed and is **not** real prices.
- **The tail notebook uses real *results*, de-identified.** `trades_deidentified.parquet` contains only
  an anonymized `stock_id`, sector, entry *year* (no exact dates), holding length, return, the worst
  single-day move, the pre-peak drawdown, and the exit reason. **No tickers, no dates, no prices, no
  company names.** It was produced internally from the confirmed-regime trade record; only this
  de-identified output is shared.

## Files

- `pipeline.py` : the causal pipeline (`build_index`, `regime_flags`, `good_runs`, `sector_momentum_top`, `detect_leaders`, `simulate_trades`), generic over any long-format daily OHLC table.
- `synthetic.py` : the synthetic OHLC generator used by notebook 1.
- `build_notebooks.py` : assembles the two `.ipynb` from cell sources.
- `trades_deidentified.parquet` / `.csv` : the shareable, anonymized real results.
- `leaders_lead_whitepaper.pdf` : the white paper.

## Run

```bash
pip install pandas numpy matplotlib scipy nbformat jupyter
jupyter lab        # open either notebook and Run All
```

Both notebooks execute top-to-bottom in under a minute. `pipeline.py` and `synthetic.py` must sit
alongside the notebooks (they do).

## Disclaimer

This is a research case study for informational and educational purposes only. It is **not investment
advice**, nor an offer, solicitation, or recommendation. All results are hypothetical and computed gross
of transaction costs and taxes; the short holding periods imply high turnover and predominantly
short-term tax treatment, so realized after-tax returns would be materially lower. Past performance does
not guarantee future results. "Russell Mid-Cap" is used as a descriptive label for the U.S. mid-cap
segment; the universe and benchmark are a Russell-Midcap-style universe and a cap-weighted total-return
index built from its constituents, not the licensed FTSE Russell Midcap Index.

## License

The code in this repository (the notebooks, `pipeline.py`, `synthetic.py`, and `build_notebooks.py`) is
released under the MIT License; see `LICENSE`. The white paper (`leaders_lead_whitepaper.pdf`), including
its text and figures, is © 2026 Ryan Tam, all rights reserved.
