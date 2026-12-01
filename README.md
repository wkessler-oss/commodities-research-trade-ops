# Commodities research and trade-operations platform

An end-to-end platform covering market data, fundamentals, price analytics, trade
operations and research. Market and fundamental data are real. Trade data, when that
module is added, will be simulated and labeled as such.

## Status

| Module | State |
|---|---|
| Data layer: ingestion, storage, data controls | Done |
| Data layer: fundamentals and price analytics | Next |
| Dashboard and scheduled refresh | Planned |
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
uv run pytest
```

`refresh` and `check` exit non-zero on failure, so they can gate a scheduled job.

## Data layer

| Data | Coverage | Source |
|---|---|---|
| Crude and gas fundamentals: stocks, supply, demand, trade | 8 weekly crude, 1 weekly gas, 5 monthly crude, 10 monthly gas series, from 2010 | US Energy Information Administration |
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

### Known limits

- Futures are front-month continuous and **not roll-adjusted**. Roll dates create jumps
  that are not tradable returns.
- The price endpoint is unofficial and may change or rate-limit. Early Brent history has
  inconsistent and missing bars, which the controls flag.
- `as_of` uses conservative release lags and the *latest revision* of each value. It does
  not recover the figure as first published.
- Some futures bars, daily and hourly, carry a price but zero volume. Volume-weighted
  measures must exclude them.

## Layout

```
config/catalog.toml            instruments and series
src/commodity_platform/
  ingestion/                   download and parse each source
  schema.sql, db.py            storage and revision tracking
  quality.py                   data controls
  queries.py                   read API for analytics and the dashboard
  cli.py                       cplat command
tests/
```
