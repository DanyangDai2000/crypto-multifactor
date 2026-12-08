# crypto-multifactor

Cross-sectional multi-factor research on Binance USDT-M perpetual futures, daily frequency.
Built as a **research audit trail**, not a track record.

**Status — closed, 2026-12-07. Verdict — No-Go.** No further features will be added; only
reproducibility fixes and bug fixes. The project is kept because the falsification is the result:
the same scaffolding that produced a 0.61 Sharpe also produced the four pieces of evidence that
disqualify it. The dataset behind every number here is archived as a release asset
(`data-freeze-2026-10-31`) so the reported figures stay recomputable as the live archive grows.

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

- **Deflated Sharpe Ratio = 0.600**, deflating across **N = 651** trials — the sum of the six ledger
  groups (factor screens, parameter grid, sensitivity, tradable layer, beta management, risk
  controls). The 4 long-short variants and the 22 position-smoothing variants are reported
  separately and are **not** in this N; feeding them in on top (N = 677) gives 0.598, but that is a
  sensitivity calculation with every other DSR input held fixed — it is not an estimate of the number
  of effective independent trials. So 0.600 depends on where the trial boundary is drawn: leaving
  those variants out may overstate significance. It is not a strict bound in either direction, and it
  is not the 48-strategy grid.
- **White Reality Check p = 0.092** (benchmark = 0) and **p = 0.237** (benchmark = equal-weight same
  universe); **Hansen SPA consistent p = 0.246**. Both tests run over the **48 candidate strategies**
  in the lambda/frequency/buffer grid.
- **PBO (CSCV, S=12) = 0.652** — also **only over those 48 candidates**. It says: among the 48
  parameter combinations, the in-sample winner lands below the out-of-sample median about 65% of the
  time. It says nothing about the 651 ledger trials or the 20 design freedoms.
- **Beta explains 56.1%** of gross log return over the full sample, 27.0% in the 2024-07 diagnostic
  segment and 77.8% in the 2025-01 one.

Read together: the composite factor does not clear a defensible significance bar; the model attributes
56.1% of full-sample gross log return to beta; and selection inside that 48-cell grid does no better
than chance over the CSCV splits used. Each of the three is scoped to the sample and the candidate set
named beside it.

## Backtest at a glance

Main chain: lambda = 1, 3-day target smoothing, buffer 2.0, no per-coin cap, K = min(10, universe / 3).
Turnover is 0.72% per side per day, cumulative trading cost 2.90% of gross, cumulative funding -44.79%
in cash terms.

![Net asset value against two benchmarks](artifacts/figures/fig3_nav.png)

The fixed configuration ends at 2.91x, the equal-weight pool on the same universe at 0.56x, BTC
buy-and-hold at 6.84x. Beating the cross-sectional benchmark and losing to BTC is the entire verdict in
one picture.

![Drawdown path](artifacts/figures/fig4_drawdown.png)

Maximum drawdown is -81.97% for the fully invested chain. The ema15 cash overlay cuts it to -31.32% but
lowers Sharpe at every K, so it is reported as a diagnostic and not as a fix. Figure text is Chinese
because the underlying report is; every number quoted here is in the tables above.

Two more figures sit in the same folder: `fig1_universe.png` (point-in-time universe churn) and
`fig2_factor_ic.png` (rank IC by factor family and holding horizon).

## Labels: what is and is not out of sample

Nothing in this project is out of sample in the strict sense. The lambda, rebalance frequency and
buffer were chosen after looking at the full 2020-2026 sample, and the 2025+ data also took part in
the rolling selection below. Those stretches are therefore labelled **diagnostic period**, never
out-of-sample.

Data after the 2026-10-31 cut is scored separately by `scripts/forward_eval.py` against a frozen rule
file (`config/forward_freeze.json`). That window was not used in fitting, but it was already
observable when the rule file was written on 2026-12-06 — so it is post-cut, not unseen. See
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
| 5 tradable¹ | What is actually executable after filters and costs? | execution, exposure, k-cap, tradable NAV |

¹ Stage 5 has no CLI stage in `run_stage.py`; run it as `python -m crypto_mf.experiments.tradable`.
`run_pipeline.py` with no flags executes report stages 2–4 only; `--from-data` adds 0 and 1. Note that
`run_stage.py` prints `阶段5` for the audit chain (`audit`) under the project's own closing numbering,
which is not the same as stage 5 in the table above.

Universe: USDT-M perpetuals listed >= 180 days, ranked monthly on 30-day quote volume, Top 30, with
zero-volume placeholder candles dropped and `data_end` defined as the last date with positive quote
volume — the fix that stops delisted contracts from being silently carried. The pool for month M is
built at the end of month M-1, so membership is point-in-time.

Tuned parameters live in exactly one place, `config/strategy.yaml`, and are fingerprinted. Changing
a value there invalidates the downstream chain by construction.

## Verification chain

`scripts/verify.py` runs five independent gates:

| Gate | What it checks |
|---|---|
| `config` | every tuned parameter traces to a single source; no tuned constant is hard-coded in scripts |
| `lookahead` | universe membership is point-in-time, not reconstructed after the fact |
| `data_source` | fields and history depth on `data.binance.vision` are usable (needs network; not a checksum gate) |
| `expected` | 42 headline numbers recompute from artifacts within stated tolerances |
| `freeze` | input data hashes match the frozen manifest |

All 42 expected-value checks currently **PASS**. The gate report is committed at
`artifacts/verify/expected_report.md`, so a reader can see the tolerance each number was held to
instead of taking a table on trust. A passing gate means the named property was checked on this run
and held; it is not a proof that the pipeline is free of the bias in question.

`data_source` is a networked probe of the source, not a checksum: it issues HEAD/GET requests to
`data.binance.vision` and checks field semantics and history depth. Offline it fails, and
`verify.py all` then reports NO-GO. Skip that gate when reproducing offline and rely on `freeze`,
which is the one that compares local inputs against the sha256 manifest.

The 18 tests in `tests/` are plain functions with assertions — each file runs directly with
`.venv/bin/python tests/test_x.py`, and no pytest-specific features are used. `pytest` is not in
`requirements.txt`, so it is not needed.

## The audit layer

What differs from a standard factor backtest is `src/crypto_mf/audit/`:

- `ledger.py` — every experiment ever run, with the count feeding the Deflated Sharpe denominator.
- `freedom.py` — design-freedom ledger: **20 structural choices**, each tagged a priori vs
  full-sample, and whether it entered the DSR's N. **14 of 20 did not**, which is the uncomfortable
  number this project exists to expose.
- `overfit.py` — PBO via combinatorially symmetric cross-validation, plus RC and SPA over the grid.
- `inference.py` — White Reality Check and Hansen SPA against three benchmarks.
- `walkforward.py` — rolling evaluation. The grid is **48 candidate strategies**; the evaluation runs
  **9 rolling test segments** from 2022-09 to 2026-10 — eight of six months plus a final two-month
  stub (2026-09 to 2026-10). 48 is the number of candidates, not windows.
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
Adding a layer of rolling selection did not improve test-segment performance.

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

## Forward evaluation (post-cut, not unseen)

`config/forward_freeze.json` freezes the rule on 2026-12-06 with a data cut at 2026-10-31, and
`scripts/forward_eval.py` scores only trading days after that cut. The script refuses to run if
`strategy.yaml`'s hash has changed, and it aborts unless the frozen segment reproduces NAV
2.900129 exactly at the cut before it reports anything.

One correction to the label: the rule file was written five days after the first window closed, so
November 2026 was already observable when the rule was frozen. What makes the window usable is that
nothing in the frozen file — parameters, universe rule, factor definitions — was fitted on it, not
that its prices were unknown. Strictly unseen data starts 2026-12-07, and there is none yet.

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

`requirements.txt` pins the runtime; `numpy==2.0.2` / `pandas==2.3.3` have no Python 3.13 wheels, so
use Python 3.9. `.venv/` is not committed — if you migrated this folder from another path, rebuild it
rather than reusing it (the old `.venv/bin/pip` shebang points at the dead path; `python -m pip`
works).

### Where the data comes from

Two routes. Take the first one if the goal is to match the numbers in this file.

**Frozen archive — reproduces every number here.** The 1,818 raw files (45 MB; packed with a fixed
mtime, zeroed ownership and no gzip timestamp, so re-packing the same tree yields the same hash) are
attached to the `data-freeze-2026-10-31` release:

```bash
curl -LO https://github.com/DanyangDai2000/crypto-multifactor/releases/download/data-freeze-2026-10-31/raw_freeze_2026-10-31.tar.gz
shasum -a 256 raw_freeze_2026-10-31.tar.gz
# e38fc86d469fa82959fe6d5ddb08a285a9430030c9257157a862c1f4e4bd877d
tar -xzf raw_freeze_2026-10-31.tar.gz -C data      # creates data/raw/
```

**Live archive — studies the method, does not reproduce the numbers.** `--with-download` fetches from
`data.binance.vision`. That archive keeps growing, and the main chain has no hard data cut: the
`end: 2026-10-31` in `config/expected_values.json` is an assertion checked at the end, not a filter
applied to the panel. A run today therefore builds a longer panel and lands on different NAV, Sharpe
and drawdown, and `verify expected` fails against the values printed below. That is current
behaviour, not a bug — it is the reason the frozen archive exists.

```bash
# 0 — environment (network: PyPI)
python3.9 -m venv .venv        # any CPython 3.9; here /usr/bin/python3 is 3.9.6
.venv/bin/python -m pip install -r requirements.txt      # pinned deps, includes ccxt for download
.venv/bin/python -m pip install -e . --no-deps           # makes src/ importable

# 1 — clean the raw files into per-symbol csv (no network; needs data/raw/ from either route above)
.venv/bin/python scripts/run_stage.py stage0_data
#    add --with-download to fetch from the live archive instead of using data/raw/ — slower, and
#    the resulting panel will not match the numbers in this README (see above)

# 1b — rebuild both panels from data/raw/ with no network. There is no CLI for this: stage0 skips
#      clean whenever data/processed/ holds only the two panel files, so it is a pair of library
#      calls. Step 1b is what a fresh clone with raw data but no panels has to run.
PYTHONPATH=src .venv/bin/python - <<'PY'      # raw klines -> per-symbol csv (one call per file)
import pandas as pd
from crypto_mf.data.download import clean_frame
from crypto_mf.paths import RAW, PROCESSED
for p in sorted((RAW / "klines").glob("*.csv")):
    c, _ = clean_frame(pd.read_csv(p))
    c[["ts", "open", "high", "low", "close", "volume", "quote_volume"]].to_csv(
        PROCESSED / f"{p.stem}.csv", index=False)
PY
PYTHONPATH=src .venv/bin/python -c \
  "from crypto_mf.data import clean, funding; clean.main(); funding.main()"

# 2 — factors and portfolio (no network; 16.1 min measured for stages 0-4, of which stage1 ~14 min)
.venv/bin/python scripts/run_pipeline.py --from-data --only 0,1,2,3,4   # stages 0 to 4
#    --from-data alone keeps the default stage list (2-4); --only is what adds 0 and 1

# 3 — audit chain (no network; 8.1 min measured on 2026-12-07; budget more on a slower machine)
.venv/bin/python scripts/run_stage.py audit

# 4 — gates and tests (no network except data_source)
.venv/bin/python scripts/verify.py config
.venv/bin/python scripts/verify.py lookahead              # ~2 min
.venv/bin/python scripts/verify.py data_source            # needs network; skip offline
.venv/bin/python scripts/verify.py expected --with-audit   # 42 items; needs step 3
.venv/bin/python scripts/verify.py freeze
for f in tests/test_*.py; do .venv/bin/python "$f"; done   # 18 tests, pytest not required

# 5 — post-cut window (needs data/forward/, filled by scripts/fetch_forward.py --month YYYY-MM)
PYTHONPATH=src .venv/bin/python scripts/forward_eval.py
```

`verify.py all` runs the five gates in sequence but leaves `artifacts/verify/expected_report.md` at
the 20 core items; rerun `expected --with-audit` afterwards if you want the 42-item report.

Status of these commands as of the 2026-12-07 check: steps 0, 4 and 5 were run end to end in a
throwaway venv (`/usr/bin/python3`, 3.9.6; `requirements.txt` then `-e . --no-deps`) — five gates
PASS, `expected --with-audit` 42/42, 18/18 tests, and step 5 reproduced NAV 2.900129 at the cut.

Step 2 was re-run on 2026-12-07 from the committed panels, in a throwaway copy of the folder so the
original artifacts stayed untouched: 16.1 min, exit 0, `expected` 20/20, and **160 of 161** artifact
files came out byte-identical. The one difference is `symbol_metadata.csv` /
`kline_quality_report.csv`, where 525 `status_final` values flip because that field is defined
against the wall clock — see limitation 6.

Step 1b (rebuild both panels from `data/raw/`, no network) was re-run on 2026-12-07 in the same kind
of throwaway copy: 917 `clean_frame()` calls on the raw per-symbol files produced 625,200 rows, and
`klines_daily.csv`, `funding_raw.csv` and `funding_daily.csv` all came out **byte-identical** to the
committed ones. It is a pair of library calls rather than a packaged command, which is why it is
spelled out above instead of hidden behind a script name.

Step 3 (the audit chain) was re-run on 2026-12-07, also in a throwaway copy: **8.1 min**, exit 0,
`expected --with-audit` **42/42** on the rebuilt artifacts. **156 of 161** artifact files came out
byte-identical in that particular run; the five that differed were the four SVG figures (a `dc:date`
timestamp plus matplotlib's per-process random element ids — the PNG renders of the same figures have
identical pixel payload) and one float row in `rigor/overfit/rc_spa.csv`.

That last one was not a stale artifact: `universe_by_month()` returns sets, and the equal-weight pool
benchmark summed the member returns in set-iteration order, which Python randomises per process
(`PYTHONHASHSEED`). The row moved in the last two or three bits on every fresh process, so 156 was
also a draw rather than a fixed number. Sorting the column list in `audit/overfit.py` made the row
deterministic (checked across hash seeds); the CSV was regenerated once. A second full run of the
audit chain on 2026-12-07 (**482.6 s**, exit 0, `expected --with-audit` 42/42 on the rebuilt set) left
**157 of 161** files byte-identical, and the only four differences are the SVG figures — their
`dc:date` and matplotlib's random element ids differ, while the PNG renders are identical pixel for
pixel. So 161/161 is not reachable from this pipeline without touching the figure metadata; 157 is.
Nothing that feeds a reported number moved in any of this: the p-values, the chosen strategy and the
expected-value gate are unaffected.

Step 1's network download (`--with-download`) was exercised on 2026-12-07 against an incremental copy
of `data/raw/`. It works — and it is the one item in this list whose outcome is not a pass. The live
archive now runs to 2026-11-30, thirty days beyond the frozen panel, so the download path builds a
different dataset rather than a reproduction. The frozen archive described under *Where the data
comes from* exists to close that gap.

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
  experiments/ stage2_portfolio  stage4_robustness  tradable  tradable_smooth  beta_management  long_short
  audit/       ledger  freedom  overfit  inference  walkforward  sign_audit  tables  figures
               rigor  rigor2
  verify/      config_consistency  lookahead  data_source  expected  freeze
scripts/     run_pipeline.py  run_stage.py  verify.py  fetch_forward.py  forward_eval.py
docs/        口径审计.md  V1_诊断报告.md
tests/       18 tests
artifacts/   per-stage outputs, figures, gate reports, forward/
```

## Known limitations

1. **Nothing here is out of sample.** Parameters were set on the full sample; 2025+ is a diagnostic
   period, not a holdout. The forward window is post-cut rather than unseen, and it is 30 days old.
2. **Cost is a constant.** 4 bp taker + 5 bp slippage, flat. Real execution on small-cap perpetuals
   is state-dependent; `artifacts/rigor/capacity.csv` is an approximation, not a book simulation.
3. **Funding is charged as cash and enters the score only as a cost penalty.** Lambda = 1 pushes
   expensive-to-hold names down the ranking — cost avoidance, not return prediction:
   `funding_z_30d` has a standalone IC of −0.003 (q = 0.52). The cash it actually costs is −44.79%
   of NAV over the full sample.
4. **The pool is thin.** Top 30 by liquidity means concentration limits bind most of the time; the
   `k_cap` sweep shows capping only costs return here.
5. **Selection was not pre-registered.** The design-freedom ledger documents this rather than fixing
   it. What exists from 2026-12-06 is a recorded freeze: `config/forward_freeze.json` pins the
   parameters, the universe rule, the data cut, the expected NAV at the cut and the decision
   threshold, and refuses to run if `strategy.yaml`'s hash moves. It does not hash the code, and the
   file carries no third-party timestamp — so it is a recorded freeze, not an immutable
   pre-registration.
6. **One derived field depends on the wall clock.** `status_final` in `symbol_metadata.csv` and
   `kline_quality_report.csv` is `delisted` when `data_end` is more than 30 days before *today*, so
   the same frozen data yields `trading` on one run date and `delisted` 30 days later. Nothing reads
   the field downstream and no reported number moves, but a reader diffing two runs will see ~525
   rows flip. Anchoring the comparison to `max(data_end)` instead of `date.today()` would make it
   stable; that change has not been made.
7. **Three more equal-weight means still sum in set order.** `universe_by_month()` returns sets, so any
   code that iterates a pool and then averages its members depends on `PYTHONHASHSEED`. The pool
   benchmark in `audit/overfit.py` was sorted and regenerated; these three were left as they are:
   `portfolio/baselines.py:25` (equal-weight benchmark), `experiments/stage4_robustness.py:414`
   (held vs unheld split), `scripts/forward_eval.py:239` (the post-cut pool return). Each can move a
   printed value in the last two or three bits between processes — order 1e-16 relative, i.e. below
   every tolerance in `config/expected_values.json` (the tightest is 1e-6) and far below the distance
   from any reported value to its decision threshold. They were not fixed in the same pass because each
   would rewrite its artifact set and none of them feeds a number that changes sign or crosses a
   threshold; sorting the column list the same way would be the fix if these files are ever
   regenerated for another reason.

## License

Code is MIT — see `LICENSE`. The raw files under `data/raw/` are Binance's public archive data,
redistributed under Binance's terms rather than MIT, and bundled only so the frozen panel stays
recomputable.
