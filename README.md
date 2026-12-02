# Commodities research and trade-operations platform

An end-to-end platform covering market data, fundamentals, price analytics, trade
operations and research. Market and fundamental data are real. Trade data, when that
module is added, will be simulated and labeled as such.

## Status

| Module | State |
|---|---|
| Data layer: ingestion, storage, data controls | Done |
| Data layer: fundamentals and price analytics | Done |
| Dashboard and scheduled refresh | Next |
| Trade blotter, reconciliation and exceptions | Planned |
| Execution quality, risk and controls | Planned |
| Equity-linked energy model and options view | Planned |
| Signal backtesting, third commodity | Planned |

## Quick start

Requires [uv](https://docs.astral.sh/uv/). No API keys.

```bash
uv sync
uv run cplat refresh   # download everything (about 10 seconds)
uv run cplat check     # run data-quality controls
uv run cplat status    # what is stored, and how current it is
uv run cplat fundamentals   # stocks vs five-year range, crude and gas balances
uv run cplat prices         # returns, volatility, correlation, Brent-WTI spread
uv run cplat export         # all research tables to data/research_<date>.xlsx
uv run pytest
```

`refresh` and `check` exit non-zero on failure, so they can gate a scheduled job.
`fundamentals`, `prices` and `export` take `--as-of YYYY-MM-DD` to use only data that
had been published by that date.

## Data layer

| Data | Coverage | Source |
|---|---|---|
| Crude and gas fundamentals: stocks, supply, demand, trade | 10 weekly crude, 1 weekly gas, 5 monthly crude, 10 monthly gas series, from 2010 | US Energy Information Administration |
| Spot prices: WTI, Brent, Henry Hub | Daily, from 2010 | US Energy Information Administration |
| Front-month futures (WTI, Brent, Henry Hub) and three energy ETFs | Daily from 2010, hourly for about two years | Yahoo Finance |

The instruments and series are defined in `config/catalog.toml`. Data lands in SQLite at
`data/platform.db` (override with `COMMODITY_DB`), which is never committed.

### How it protects accuracy

- **Verified input.** Each file must carry the expected series ID and unit. Each price
  response must match the requested symbol, currency and bar size.
- **Completed bars only.** The session in progress is never stored as final.
- **Full audit trail.** When a source changes a number, the old value is logged to
  `revisions` first. Repeating a refresh with unchanged data writes nothing.
- **All-or-nothing loads.** Each dataset loads in one transaction. A response with much
  less history than is stored is rejected. One failing source does not block the others.
- **Point-in-time queries.** `queries.series(..., as_of=date)` hides periods not yet
  published on that date, so backtests cannot look ahead.
- **Logged controls.** `check` tests staleness, gaps, price ranges, outliers, zero volume,
  futures against spot, and components against totals. Findings are stored; data is never altered.

## Fundamentals

`fundamentals.py`, shown by `cplat fundamentals`.

- **Against the five-year range.** Each value is compared with the same calendar date in
  each of the previous five years: average, minimum, maximum, and last year. Weekly reports
  fall on a different weekday each year, so the earlier value is interpolated between the
  two reports around that date. The current year never enters its own range, and a date
  without all five earlier years gets no average.
- **Weekly crude balance (kbbl/d).** Production, transfers to crude supply, imports,
  exports and refinery input give an implied stock change. The actual change in
  commercial plus SPR stocks differs from that by EIA's "unaccounted for crude".
- **Monthly gas balance (bcf/d).** Dry production, imports, exports and consumption
  against the change in working gas. Monthly totals are converted to daily rates.

**How it was checked**

- The crude balance's unaccounted figure matches EIA's published series to within 2
  kb/d, which is rounding, in every week since 2016 except two (133 kb/d on 1 Jan 2016 and
  28 kb/d on 22 Dec 2023). Earlier weeks differ more often. `cplat check` fails if any of
  the latest 52 weeks is more than 5 kb/d out, which catches a wrong or missing component.
- For lower-48 gas storage in the week to 20 Nov 2026, the five-year average here is
  3,776 bcf. EIA published 3,778 bcf; its exact interpolation method is not reproduced.
- The gas balance residual (mean −0.3 bcf/d since 2010) holds EIA's balancing item and
  supplemental fuels. It is not reconciled to a published figure.

## Price analytics

`prices.py` and `rolls.py`, shown by `cplat prices`.

- **Returns without roll jumps.** Each future's last trading day is computed from the
  exchange's rule (NYMEX WTI, NYMEX Henry Hub, ICE Brent before and after its 2016 rule
  change), using the instrument's own sessions as business days. A return that would
  compare two contracts is dropped, as is any return involving a zero or negative price.
  ETF returns use the distribution-adjusted close.
- **Measures.** Returns over 1 day to 1 year and year to date, 20-day and 1-year
  annualized volatility, 52-week range, maximum drawdown, return correlations, and the
  Brent–WTI spread. The spread uses EIA spot prices because the two front-month futures
  often refer to different delivery months.

**How it was checked**

- Against single-contract prices, the computed rolls match the latest switches in the
  data: WTI on 23 Nov, Henry Hub on 27 Nov, and Brent on 2 Nov and 1 Dec 2026.
- In each of four periods from 2010 to 2026, WTI and Henry Hub volume jumps most on the
  computed first session after expiry, compared with the sessions around it.
- The Brent series behaves differently by period: in 2013–2018 it repeats the expired
  contract's price for one extra session. So two Brent sessions are dropped per roll,
  which costs one valid return per month since 2019.

## Excel export

`cplat export` writes every table above to one workbook, with a notes sheet stating the
cutoff date and method. Percentages and dates are formatted as such.

## Known limits

- Futures are front-month continuous and **not back-adjusted**. Returns skip roll sessions
  instead, and those sessions count as zero in compounded returns. Price levels and
  52-week ranges still contain roll jumps.
- The price endpoint is unofficial and may change or rate-limit. Early Brent history has
  inconsistent and missing bars, which the controls flag.
- `as_of` uses conservative release lags and the *latest revision* of each value. It does
  not recover the figure as first published.
- Some futures bars, daily and hourly, carry a price but zero volume. Volume-weighted
  measures must exclude them.
- Roll dates past the last stored session assume weekdays other than US federal holidays
  are trading days. A missing session in the data shifts a computed roll date; the
  `missing_day` check flags such gaps.
- Coverage is US only.

## Layout

```
config/catalog.toml            instruments and series
src/commodity_platform/
  ingestion/                   download and parse each source
  schema.sql, db.py            storage and revision tracking
  quality.py                   data controls
  queries.py                   read API for analytics and the dashboard
  fundamentals.py              five-year ranges, crude and gas balances
  rolls.py                     futures last trading days
  prices.py                    returns, volatility, correlation, spreads
  reports.py                   terminal tables and Excel export
  cli.py                       cplat command
tests/
```
