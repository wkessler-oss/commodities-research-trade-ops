# Commodities research and trade-operations platform

[![Tests](https://github.com/wkessler-oss/commodities-research-trade-ops/actions/workflows/ci.yml/badge.svg)](https://github.com/wkessler-oss/commodities-research-trade-ops/actions/workflows/ci.yml)
[![Data refresh](https://github.com/wkessler-oss/commodities-research-trade-ops/actions/workflows/refresh.yml/badge.svg)](https://github.com/wkessler-oss/commodities-research-trade-ops/actions/workflows/refresh.yml)

An end-to-end platform covering market data, fundamentals, price analytics, trade
operations and research. Market and fundamental data are real. **Trades are simulated**:
synthetic orders and operations events, priced from real market data, and labeled as
simulated in the database, the command output and this README.

## Status

| Module | State |
|---|---|
| Data layer: ingestion, storage, data controls | Done |
| Data layer: fundamentals and price analytics | Done |
| Dashboard, scheduled refresh and CI | Done |
| Trade blotter and lifecycle (simulated) | Done |
| Reconciliation and exception engine, Excel report | Next |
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
uv run cplat dashboard      # Streamlit dashboard at http://localhost:8501
uv run cplat simulate       # rebuild the simulated trading desk (--seed N)
uv run cplat blotter        # lifecycle status, orders and latest simulated trades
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

## Dashboard

`cplat dashboard` serves a Streamlit page on this machine only. It reads the same SQLite
store as the command line, through a read-only connection.

![Markets tab](docs/dashboard-markets.png)

- **Markets.** Latest price and 1-day return for each instrument. Growth of 100 and
  20-day realized volatility over a chosen window, the Brent–WTI spot spread against its
  1-year average, return correlations, and the full price summary. Each instrument keeps
  one colour on every chart, whatever is selected.
- **Fundamentals.** Headline stocks and production against the five-year average. Any
  headline series against its shaded five-year range. Weekly and monthly snapshot tables,
  the weekly crude balance with its reconciliation to EIA, and the monthly gas balance.
- **Data quality.** Findings from the last `cplat check`, the latest download attempt
  and last success for every dataset, and the revision log.
- **Point in time.** A sidebar switch views everything as of an earlier date, using the
  same `as_of` rules as the command line. The data-quality tab always shows the current
  state.

Trades and Breaks tabs come with the trade-operations module.

![Fundamentals tab](docs/dashboard-fundamentals.png)

**How it was checked**

- Tests run the page headlessly (Streamlit's `AppTest`) on synthetic history: every tab
  renders, the as-of view hides later data, and an empty store offers a download and
  writes nothing until asked.
- The volatility chart's last point equals the price summary's 20-day volatility. The
  growth chart starts at 100 and carries a level across another market's holiday. Number
  formats and colours have their own tests.
- Each test was checked by breaking the code it covers: nine planted bugs, all caught.
- The rendered page was screenshotted and reviewed in a browser, and the browser console
  logged no errors.

## Trade blotter and lifecycle (simulated)

`trading/`, run by `cplat simulate` and shown by `cplat blotter`.

A simulated desk trades the three futures and three ETFs over the last six months of
intraday data, about five orders a session across three traders, three brokers and three
fund accounts. All names are generic. The orders, sizes, timing, allocations and
operations events are synthetic. **Every price is real.**

- **Orders and fills.** An order arrives in the US day session (futures 08:00–13:30
  Chicago, ETFs 09:30–16:00 New York) at the open of a stored hourly bar. It works over
  the next one to four bars. Each fill is priced inside that bar's real high-low range, on
  the instrument's tick grid. Three in ten orders carry a limit price and fill only where
  the bar reached it. Anything unfilled at the close is cancelled, done for the day.
- **Futures contracts.** Each futures trade is in the contract the stored front-month
  price referred to that day, such as CLF27, from the exchange expiry rules. No trades
  are simulated from two sessions before an expiry until the price series has switched
  contracts, so contract and price always agree.
- **Lifecycle.** Orders go NEW → PARTIALLY_FILLED → FILLED or CANCELLED. Each filled
  order is allocated to one to three accounts at its average price. Each allocation goes
  ALLOCATED → CONFIRMED → SETTLED (ETFs, delivery versus payment) or CLEARED (futures,
  at the clearing house). ETFs settle T+1 on US settlement days, which skip Columbus Day
  and Veterans Day, and T+2 before 28 May 2024.
- **Exceptions on purpose.** About 5% of confirmations arrive the next day, 1% never
  arrive, and 3% of ETF settlements fail and settle one to three days late. These are what
  reconciliation, the next module, has to find.
- **Controls in the ledger.** Every change goes through one ledger that rejects an illegal
  state change, a fill beyond the order size, allocations that do not add up to the fills,
  and any event dated before the previous one. Each change is written to an append-only
  `lifecycle_events` table. Database constraints reject any row not marked simulated.
- **A clock.** Nothing is recorded after the end of the latest stored bar, so recent
  trades are still unconfirmed or unsettled, as on a real desk. Only completed sessions
  are traded. The same seed and data give the same desk.

**How it was checked**

- On the stored data, all 1,082 fills of the default run lie inside the real hourly bar
  they fall in. No limit is breached, no fill precedes its order, and no futures trade
  falls in a blocked expiry window.
- That check found a real bug. On the day after Thanksgiving the source's hourly bars
  start on the half hour and one lasts 30 minutes, so fills had been timed into the next
  bar. Bars now end where the next one starts, and a test reproduces that day.
- Tests cover front contracts on and around expiry days, settlement dates across
  holidays and the T+1 switch, every ledger rule, determinism, the clock, an unfinished
  session, and the exception rates. Breaking the code on purpose in 22 places made the
  tests fail in 21. The remaining change cannot alter a result while bars last an hour.

## Automation

Two GitHub Actions workflows, in `.github/workflows/`.

- **Tests** (`ci.yml`). On every push and pull request: locked install, `ruff`, and the
  full test suite on Python 3.11, 3.12 and 3.13. Tests use no network.
- **Data refresh** (`refresh.yml`). Weekdays at 22:30 UTC, on demand, and when the
  pipeline's code changes. It runs `refresh`, `check` and `export`, writes the results to
  the run summary, and keeps the workbook and logs as a run artifact for 30 days. A failed
  download or a control error fails the run, and GitHub's default notifications email
  the failure. The database is carried between runs in the Actions cache, so revisions
  are tracked run to run.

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
- The dashboard is not hosted. It runs locally on a downloaded store.
- Simulated fills are drawn uniformly inside each hourly bar's range, so they carry no
  built-in market impact. Allocation, confirmation and settlement timings are stylized.
  Futures positions are not rolled or closed before expiry.
- The Actions cache is not permanent storage: GitHub evicts entries unused for 7 days,
  and turns off scheduled workflows in a repository with no activity for 60 days. Either
  way the next run downloads the full history again; only the revision log restarts.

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
  dashboard/                   Streamlit page (app.py), its data, charts and tables
  trading/                     simulated desk: contracts, lifecycle ledger, simulator,
                               blotter views
  cli.py                       cplat command
tests/
.github/workflows/             tests and scheduled data refresh
docs/                          dashboard screenshots
```
