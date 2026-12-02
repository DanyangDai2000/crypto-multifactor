# crypto-multifactor

Cross-sectional multi-factor research on Binance USDT-M perpetual futures, daily frequency.
Built as a **research audit trail**, not a track record.

## What this is

A full pipeline from raw exchange data to a tradable signal, wrapped in a verification chain that
lets every reported number be recomputed from the artifacts it claims to come from.

The headline result is **negative**, and that is the point:

| | Full sample (2020-09 → 2026-10) | Out-of-sample (2025-01 →) |
|---|---|---|
| Annualised return | +18.98% | −44.34% |
| Annualised volatility | 73.51% | — |
| Sharpe | 0.609 | −0.257 |
| Maximum drawdown | −81.97% | −63.48% |

And once multiple testing is priced in honestly:

- **Deflated Sharpe Ratio = 0.600**, deflating across **N = 651** trials in the experiment ledger.
- **White Reality Check p = 0.092** (benchmark = 0) and **p = 0.237** (benchmark = equal-weight same universe).
- **Hansen SPA consistent p = 0.246**; **PBO (CSCV, S=12, 924 combinations) = 0.652**.
- **Beta explains 56.1%** of gross log return in-sample and **77.8%** out-of-sample.

Read together: the composite factor does not clear a defensible significance bar, more than half of
the "alpha" is market beta, and the selection procedure has a 65% probability of overfitting.
The repository keeps that on the record instead of tuning until it disappears.

## What this is not

Not an investment strategy, not a claim of alpha, not a backtest to be quoted. Slippage and taker
fee are constants rather than estimated from the book; funding is charged but liquidation and margin
dynamics are out of scope.

## Pipeline

Six stages, each writing a versioned artifact set under `artifacts/`.

| Stage | Question | Output |
|---|---|---|
| 0 data | Which contracts exist, and when were they liquid? | point-in-time universe snapshots, quality report |
| 1 factor | Which characteristics carry cross-sectional information? | IC series, decay, neutralised IC, quantile returns |
| 2 portfolio | How do ranking, sizing and funding cost interact? | baseline / cap / funding / rebalance / period sweeps |
| 3 risk | How much of the return is exposure? | NAV, regime diagnostics, 17 sizing variants |
| 4 robustness | Does it survive cost, capacity and sub-period changes? | 4a-4d robustness blocks |
| 5 tradable | What is actually executable after filters and costs? | execution, exposure, k-cap, tradable NAV |

Universe: USDT-M perpetuals listed >= 180 days, ranked monthly on 30-day quote volume, Top 30, with
zero-volume placeholder candles dropped and `data_end` defined as the last date with positive quote
volume — the fix that stops delisted contracts from being silently carried.

Tuned parameters live in exactly one place, `config/strategy.yaml`, and are fingerprinted. Changing
a value there invalidates the downstream chain by construction.

## Verification chain

`scripts/verify.py` runs five independent gates:

| Gate | What it proves |
|---|---|
| `config` | every tuned parameter traces to a single source; no magic numbers in scripts |
| `lookahead` | universe membership is point-in-time, not reconstructed after the fact |
| `data_source` | raw Binance files match recorded checksums |
| `expected` | 42 headline numbers recompute from artifacts within stated tolerances |
| `freeze` | input data hashes match the frozen manifest |

All 42 expected-value checks currently **PASS**. The gate report is committed at
`artifacts/verify/expected_report.md`, so a reader can see the tolerance each number was held to
instead of taking a table on trust.

`pytest` adds 18 tests across five files: backtest reproducibility, config consistency, data
quality, no-lookahead, and audit wiring.

## The audit layer

What differs from a standard factor backtest is `src/crypto_mf/audit/`:

- `ledger.py` — every experiment ever run, with the count feeding the Deflated Sharpe denominator.
- `freedom.py` — design-freedom ledger: **20 structural choices**, each tagged a priori vs
  full-sample, and whether it entered the DSR's N. **14 of 20 did not**, which is the uncomfortable
  number this project exists to expose.
- `overfit.py` — PBO via combinatorially symmetric cross-validation.
- `inference.py` — White Reality Check and Hansen SPA against three benchmarks.
- `walkforward.py` — 48-window and nested walk-forward evaluation.
- `sign_audit.py` — verifies factor direction was not flipped after seeing returns.

Sensitivity is reported as a range, not a point: holding width K alone moves NAV from 0.52x to
6.83x, and lambda, rebalance frequency and pool width each move it further. Those ranges sit in
`artifacts/rigor/design_freedom.csv` next to the value actually chosen.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -e .
.venv/bin/python scripts/run_pipeline.py     # stages 0 to 5
.venv/bin/python scripts/verify.py all       # five gates
.venv/bin/pytest -q                          # 18 tests
```

Data is downloaded from Binance's public archive and frozen by hash; `data/` is not committed.

## Layout

```
config/      strategy.yaml  universe.yaml  expected_values.json  paths.yaml
src/crypto_mf/
  data/        download  clean  universe  quality  funding
  factors/     engine  research
  portfolio/   construction  backtest  ledger
  risk/        controls  audits
  audit/       ledger  freedom  overfit  inference  walkforward  sign_audit  tables  figures
  verify/      config_consistency  lookahead  data_source  expected  freeze
scripts/     run_pipeline.py  run_stage.py  verify.py
tests/       18 tests
artifacts/   per-stage outputs, figures, gate reports
```

## Known limitations

1. **Cost is a constant.** 4 bp taker + 5 bp slippage, flat. Real execution on small-cap perpetuals
   is state-dependent; `artifacts/rigor/capacity.csv` is an approximation, not a book simulation.
2. **Funding is charged, not used as a signal.** Lambda penalises expensive-to-hold names, but the
   funding series is not used predictively.
3. **The pool is thin.** Top 30 by liquidity means concentration limits bind most of the time; the
   `k_cap` sweep shows capping only costs return here.
4. **Selection was not pre-registered.** The design-freedom ledger documents this rather than fixing
   it. A clean version would freeze the factor list before looking at returns.
