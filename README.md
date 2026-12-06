# crypto-multifactor

Cross-sectional multi-factor research on Binance USDT-M perpetual futures, daily frequency.
Built as a **research audit trail**, not a track record.

## What this is

A full pipeline from raw exchange data to a tradable signal, wrapped in a verification chain that
lets every reported number be recomputed from the artifacts it claims to come from.

The full write-up is `RESEARCH_REPORT.md` (sections 1-7 plus appendices); this README is the summary.
Where the two differ, the report owns the numbers and `artifacts/verify/expected_report.md` owns the
recomputation.

The headline result is **negative**, and that is the point:

| | Full sample 2020-09-02 → 2026-10-31 | Diagnostic 2024-07-01 → | Diagnostic 2025-01-01 → |
|---|---|---|---|
| Trading days | 2,236 | 853 | 669 |
| Net return | +190.01% | −12.77% | −44.34% |
| Annualised return | +18.98% | — | — |
| Annualised volatility | 73.51% | — | — |
| Sharpe | 0.609 | +0.205 (arithmetic) | −0.257 |
| Maximum drawdown | −81.97% | — | −63.48% |

Across the five cut points we report, the diagnostic segment runs from **−11.12% to −44.34%**, so the
single −44.34% figure is the worst of five, not a summary of them. The main cut is the earliest one (2024-07): it is the
longest of the five, and it does not start just after the 2024-Q4 peak. That choice was made after
seeing all five and is not a pre-registered rule; the full ladder is tabulated in
`RESEARCH_REPORT.md` §5.4, so a reader can switch cuts.

And once multiple testing is priced in honestly:

- **Deflated Sharpe Ratio = 0.600**, deflating across **N = 651** trials in the experiment ledger
  (this number covers every sweep ever run, not the 48-strategy grid).
- **White Reality Check p = 0.092** (benchmark = 0) and **p = 0.237** (benchmark = equal-weight same
  universe); **Hansen SPA consistent p = 0.246**. Both tests run over the **48 candidate strategies**
  in the lambda/frequency/buffer grid.
- **PBO (CSCV, S=12) = 0.652** — also **only over those 48 candidates**. It says: among the 48
  parameter combinations, the in-sample winner lands below the out-of-sample median about 65% of the
  time. It says nothing about the 651 ledger trials or the 20 design freedoms.
- **Beta explains 56.1%** of gross log return over the full sample, 27.0% in the 2024-07 diagnostic
  segment and 77.8% in the 2025-01 one.

Read together: the composite factor does not clear a defensible significance bar, most of the
"alpha" is market beta, and parameter selection inside a 48-cell grid is coin-flip reliable.

## Labels: what is and is not out of sample

Nothing in this project is out of sample in the strict sense. The lambda, rebalance frequency and
buffer were chosen after looking at the full 2020-2026 sample, and the 2025+ data also took part in
the rolling selection below. Those stretches are therefore labelled **diagnostic period**, never
out-of-sample.

The only genuinely unseen data is what arrived after 2026-10-31, and that is handled separately by
`scripts/forward_eval.py` against a frozen rule file (`config/forward_freeze.json`). See
*Forward evaluation* below. The full reconciliation between the gate report and this README, with
the six places they used to disagree, is in `docs/口径审计.md`.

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
volume — the fix that stops delisted contracts from being silently carried. The pool for month M is
built at the end of month M-1, so membership is point-in-time.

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
- `overfit.py` — PBO via combinatorially symmetric cross-validation, plus RC and SPA over the grid.
- `inference.py` — White Reality Check and Hansen SPA against three benchmarks.
- `walkforward.py` — rolling evaluation. The grid is **48 candidate strategies**; the evaluation runs
  **9 windows** of six months each, from 2022-09 to 2026-10. The earlier "48-window" wording was
  wrong: 48 is the number of candidates, not windows.
- `sign_audit.py` — verifies factor direction was not flipped after seeing returns.

Two facts about the rolling evaluation, both uncomfortable:

1. **All nine windows picked the same combination** (`lam1.0_f3_b2.5`). Fix that rule at 2022-09-01
   and run it straight through, and you get the same Sharpe, 0.3565, digit for digit. So 0.3565 is
   the record of one rule applied over four years, not of a selection procedure that adapted.
2. **The shipped configuration is not what the walk-forward picks.** The shipped buffer is 2.0; every
   window picked 2.5, and 2.5 also has the higher full-sample Sharpe (0.6229 vs 0.6088). The shipped
   setting came from a full-sample comparison, not from rolling selection.

The nested version — 96 candidates, with the tail weight (i.e. the factor set) also inside the
selection — picks three distinct configurations and lands at Sharpe 0.3305, below the 48-cell grid.
Adding a layer of rolling selection did not buy out-of-sample performance.

Sensitivity is reported as a range, not a point: holding width K alone moves NAV from 0.52x to
6.83x, and lambda, rebalance frequency and pool width each move it further. Those ranges sit in
`artifacts/rigor/design_freedom.csv` next to the value actually chosen.

## Lookahead audit

Checked item by item, all six steps pass:

| Step | Implementation |
|---|---|
| universe | asof = month end, effective next month; the 2026-10 pool uses 2026-09-30 data |
| factors | `rolling(30)` volatility and tail counts; cross-sectional MAD + z-score on the same day |
| signal to fill | `positions = targets.shift(1)`; signal at close t, fill at open t+1 |
| return attribution | overnight gap carried by the t-1 position, intraday by the t position |
| cost | `delta[t] = positions[t] − positions[t−1]`, charged at the t open |
| rolling selection | train window ends at the previous month end, test window is the next six months, no overlap |

Three structural deviations remain, and they are not lookahead but they do weaken independence:
the candidate grid and the factor set were chosen after seeing full-sample results (exposed in the
design-freedom ledger rather than fixed by the walk-forward); the buffer state carries across
windows, so segment returns are not independent; and cost is a constant.

## Forward evaluation (unseen data)

`config/forward_freeze.json` freezes the rule on 2026-12-06 with a data cut at 2026-10-31, and
`scripts/forward_eval.py` evaluates only what arrived after that cut. The script refuses to run if
`strategy.yaml`'s hash has changed, and it aborts unless the frozen segment reproduces NAV
2.900129 exactly at the cut before it reports anything.

Result for the first window, 2026-11-01 to 2026-11-30 (30 trading days):

| | Return |
|---|---|
| Strategy | −20.12% |
| BTC buy-and-hold | −23.14% |
| Same-pool equal weight | −26.08% |

Thirty days cannot separate a Sharpe of 0.6 from zero, and the decision rule in the freeze file
requires 250 trading days before any conclusion. The month is recorded as beta: the market fell 23%,
the portfolio fell 20%, and the gap is what could eventually be called alpha. Positions did not
change during the month, so none of this is a trading result. Report: `artifacts/forward/report.md`.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -e .
.venv/bin/python scripts/run_pipeline.py     # stages 0 to 5
.venv/bin/python scripts/verify.py all       # five gates
.venv/bin/pytest -q                          # 18 tests
PYTHONPATH=src .venv/bin/python scripts/forward_eval.py   # forward window, if new data exists
```

Data is downloaded from Binance's public archive and frozen by hash; `data/` is not committed, and
`data/forward/` is deliberately outside the freeze manifest so that new data cannot contaminate the
frozen segment.

## Layout

```
config/      strategy.yaml  universe.yaml  expected_values.json  forward_freeze.json  paths.yaml
src/crypto_mf/
  data/        download  clean  universe  quality  funding
  factors/     engine  research
  portfolio/   construction  backtest  ledger
  risk/        controls  audits
  audit/       ledger  freedom  overfit  inference  walkforward  sign_audit  tables  figures
  verify/      config_consistency  lookahead  data_source  expected  freeze
scripts/     run_pipeline.py  run_stage.py  verify.py  forward_eval.py
docs/        口径审计.md
tests/       18 tests
artifacts/   per-stage outputs, figures, gate reports, forward/
```

## Known limitations

1. **Nothing here is out of sample.** Parameters were set on the full sample; 2025+ is a diagnostic
   period, not a holdout. The only unseen-data evidence is the forward window, which is 30 days old.
2. **Cost is a constant.** 4 bp taker + 5 bp slippage, flat. Real execution on small-cap perpetuals
   is state-dependent; `artifacts/rigor/capacity.csv` is an approximation, not a book simulation.
3. **Funding is charged, not used as a signal.** Lambda penalises expensive-to-hold names, but the
   funding series is not used predictively.
4. **The pool is thin.** Top 30 by liquidity means concentration limits bind most of the time; the
   `k_cap` sweep shows capping only costs return here.
5. **Selection was not pre-registered.** The design-freedom ledger documents this rather than fixing
   it. From 2026-12 onward the rule is frozen, so the next window is pre-registered by construction.
