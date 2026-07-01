# Systematic Trading Research — an out-of-sample post-mortem

A rigorous study of whether retail, single-instrument **directional** edges
survive on BTC. Seven strategy families, each with a pre-registered
hypothesis, unbiased event logging, realistic transaction costs, and a
strict in-sample / out-of-sample split.

**The headline result is a negative one — and that is the point.** Every
directional family that looked profitable in-sample failed out-of-sample.
This repo documents *why*, with reproducible code. The discipline shown
here — refusing to trust in-sample results — is the transferable skill.

## Methodology

Every study follows the same rules, applied before looking at results:

1. **Pre-register the hypothesis** from a structural reason ("why should
   this edge exist?"), not from a chart.
2. **Log every candidate event with filters off** — no selection bias.
3. **Model costs honestly** — commission on notional, realistic slippage.
4. **Split in-sample / out-of-sample** at a fixed date and judge only by
   out-of-sample sign-persistence, never by the in-sample fit.
5. **Report the verdict as measured** — including "no edge."

## What was tested, and what survived

| Family | Structural thesis | Out-of-sample verdict |
|---|---|---|
| False breakout | stop-run reversal | no edge (win < 0.5, tight-stop cost) |
| Asia range breakout | session expansion | in-sample edge **inverted** OOS |
| Funding-rate contrarian | positioning extremes | in-sample edge collapsed OOS |
| Trend continuation | pullback to trend | aligned ≈ counter OOS (regime beta) |
| VWAP reversion | mean reversion to fair value | no edge *even in-sample* |
| Open interest quadrants | price × positioning | no separation; pure market beta |
| Carry (funding) | long spot / short perp | **survived** — but market-neutral |

Directional accuracy out-of-sample was ~51.5% vs a ~50.3% base rate — real
but far below the ~54–59% needed to overcome binary-instrument cost
arithmetic. The one survivor (carry) is non-directional: it needs capital
and carries tail risk, so it does not fit a directional mandate.

**Conclusion:** across price, funding and open-interest data, the
intersection of *robust + directional + no-capital* was empirically empty.
Every robust edge found was non-directional; every directional signal was
dominated by a regime beta whose sign no feature predicted out-of-sample.

## Repo contents (`studies/`)

- `funding_study.py` — funding-rate contrarian study
- `oi_study.py` — open-interest quadrant study (price × OI)
- `vwap_study.py` — VWAP mean-reversion study
- `breakout_filter_study.py` / `bof_filter_study.py` — breakout & false-breakout
- `trend_pullback_study.py` / `trend_pullback_v2.py` — trend continuation
- `carry_backtest.py` — carry (long spot / short perp) from funding
- `prop_ev.py` — Monte-Carlo expected value of prop-firm challenge attempts

## Running

```bash
pip install requests pandas numpy
python studies/funding_study.py --symbol BTCUSDT --download --split 2026-01-02
```

Each script downloads public Bybit/Deribit data, caches it, and prints an
in-sample/out-of-sample breakdown. See `../exchange-data-python` for the
underlying connectors.

## Why read this

Anyone can show a backtest that looks good. This repo shows the harder,
rarer thing: a research process honest enough to kill its own ideas when
the out-of-sample data says so.
