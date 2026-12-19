# Commodities research and trade-operations platform

[![Tests](https://github.com/wkessler-oss/commodities-research-trade-ops/actions/workflows/ci.yml/badge.svg)](https://github.com/wkessler-oss/commodities-research-trade-ops/actions/workflows/ci.yml)
[![Data refresh](https://github.com/wkessler-oss/commodities-research-trade-ops/actions/workflows/refresh.yml/badge.svg)](https://github.com/wkessler-oss/commodities-research-trade-ops/actions/workflows/refresh.yml)

An end-to-end platform covering market data, fundamentals, price analytics, trade
operations and equity research. Market and fundamental data are real. **Trades are
simulated**: synthetic orders and operations events, priced from real market data, and
labeled as simulated in the database, the command output and this README.

## Status

| Module | State |
|---|---|
| Data layer: ingestion, storage, data controls | Done |
| Data layer: fundamentals and price analytics | Done |
| Dashboard, scheduled refresh and CI | Done |
| Trade blotter and lifecycle (simulated) | Done |
| Reconciliation and exception engine, Excel report (simulated) | Done |
| Dashboard Trades and Breaks tabs (simulated) | Done |
| Execution quality (simulated orders, real prices) | Done |
| Risk: positions, VaR, pre-trade and end-of-day limits (simulated) | Done |
| Dashboard Execution and Risk tabs (simulated) | Done |
| Equity-linked model: SEC filings, driver model, market comparison | Done |
| LNG exporter, product split, research note and Research tab | Done |
| Options view: implied volatility and skew around earnings | Done |
| Third commodity: distillate balance, stocks, diesel crack and futures | Done |
| Signal backtests: fundamentals and trend, point in time, net of costs | Done |
| Dashboard Backtests tab | Done |
| Gas storage forecast from the weather (NOAA degree days) | Done |
| Futures curves: single contract months, structure, spreads, the backtests' roll gap | Done |
| Margin: variation and initial margin, calls, clearing broker statement reconciliation (simulated) | Done |
| Stress tests: historical replays and curve shocks, against VaR and the limits (simulated) | Done |
| Weekly report: one static page, published to GitHub Pages | Done |

## Quick start

Requires [uv](https://docs.astral.sh/uv/). No API keys.

```bash
uv sync
uv run cplat refresh   # download everything (about 10 seconds)
uv run cplat check     # run data-quality controls
uv run cplat status    # what is stored, and how current it is
uv run cplat fundamentals   # stocks vs five-year range; crude, gas, distillate balances
uv run cplat prices         # returns, volatility, correlation, Brent-WTI, diesel crack
uv run cplat export         # all research tables to data/research_<date>.xlsx
uv run cplat dashboard      # Streamlit dashboard at http://localhost:8501
uv run cplat simulate       # rebuild the simulated trading desk (--seed N)
uv run cplat blotter        # lifecycle status, orders and latest simulated trades
uv run cplat reconcile      # reconcile them to broker and custodian files; Excel report
uv run cplat execution      # execution quality against real market data; Excel report
uv run cplat risk           # positions, P&L, VaR, stress tests, limit alerts; Excel report
uv run cplat margin         # margin calls, reconciled to the clearing broker; Excel report
uv run cplat model          # company models from SEC filings; Excel report
uv run cplat options        # implied vol, skew and the earnings move; Excel report
uv run cplat backtest       # signal backtests on the futures, net of costs; Excel report
uv run cplat forecast       # next week's gas storage change from the weather; Excel report
uv run cplat curves         # futures curves: contango, carry, spreads, moves; Excel report
uv run cplat report         # the weekly report: one static page, data/site/index.html
uv run pytest
```

Optional: the SEC's archive of full filings asks automated clients for a contact. Set
`SEC_CONTACT` (for example `export SEC_CONTACT="you@example.com"`) and `refresh` also
downloads each company's latest 10-K, which splits sales and production by product.
Without it, the company models use one realization per company. The scheduled workflow
reads it from a repository secret of the same name.

`refresh` and `check` exit non-zero on failure, so they can gate a scheduled job.
`fundamentals`, `prices`, `export`, `backtest`, `forecast` and `curves` take
`--as-of YYYY-MM-DD` to use only data that had been published by that date.

## Data layer

| Data | Coverage | Source |
|---|---|---|
| Crude, gas and distillate fundamentals: stocks, supply, demand, trade | 10 weekly crude, 6 weekly distillate, 1 weekly gas, 5 monthly crude, 10 monthly gas series, from 2010 | US Energy Information Administration |
| Heating and cooling degree days, population-weighted over the contiguous US | Daily, from 2005 | NOAA Climate Prediction Center |
| Spot prices: WTI, Brent, Henry Hub, NY Harbor ULSD (diesel) | Daily, from 2010 | US Energy Information Administration |
| Front-month futures (WTI, Brent, Henry Hub, NY Harbor ULSD) and three energy ETFs | Daily from 2010, hourly for about two years | Yahoo Finance |
| The next 13 contract months of each of the four futures | Daily, each from its listing; kept after it expires | Yahoo Finance |
| Settlements of the second and third futures contracts: WTI, Henry Hub, NY Harbor ULSD | Daily, 2010 to 5 April 2024, when EIA stopped publishing them | US Energy Information Administration |
| Three energy companies: financial facts, latest 10-K, and the time of each 8-K with results | As far back as each company's filings go | SEC EDGAR |
| Their share prices, and the 13-week Treasury bill yield | Daily, from 2010 | Yahoo Finance |
| Option quotes on their shares: bid, ask, volume, open interest | One snapshot a trading day, 11 to 16 December 2026 (best effort; see Known limits) | Nasdaq |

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
  futures against spot, components against totals, each front-month price against its
  contract's own settlement, and that no month of the latest curve is missing. Findings
  are stored; data is never altered.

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
- **Weekly distillate balance (kbbl/d), the third commodity.** Diesel and heating oil:
  refiner and blender output, imports, exports and product supplied, against the change
  in US distillate stocks. EIA does not measure weekly demand; product supplied is what
  the other four leave over. So the balance should close to rounding, and a residual means
  a series is wrong or misaligned. East Coast (PADD 1) stocks are kept too, because the
  futures deliver in New York Harbor.
- **Days of supply.** Distillate stocks over four-week average product supplied, as EIA
  computes it, against its own five-year range. With the diesel crack (below), it gives
  the market's read on how tight distillate is.

**How it was checked**

- The crude balance's unaccounted figure matches EIA's published series to within 2
  kb/d, which is rounding, in every week since 2016 except two (133 kb/d on 1 Jan 2016 and
  28 kb/d on 22 Dec 2023). Earlier weeks differ more often. `cplat check` fails if any of
  the latest 52 weeks is more than 5 kb/d out, which catches a wrong or missing component.
- For lower-48 gas storage in the week to 20 Nov 2026, the five-year average here is
  3,776 bcf. EIA published 3,778 bcf; its exact interpolation method is not reproduced.
- The gas balance residual (mean −0.3 bcf/d since 2010) holds EIA's balancing item and
  supplemental fuels. It is not reconciled to a published figure.
- The distillate balance closes to within 1.3 kb/d, which is rounding, in every week
  since June 2010 except one: −12 kb/d on 22 Dec 2023, the same week the crude balance
  misses EIA's figure. `cplat check` fails if any of the latest 52 weeks is more than 5
  kb/d out. East Coast stocks never exceed the US total.
- In the week to 4 Dec 2026, US distillate stocks were 112.7 million barrels, 5.3% below
  the five-year average and at the bottom of its range; East Coast stocks were 17.6%
  below theirs. Days of supply were 30.0 against a five-year average of 31.5. Since 2010,
  weekly days of supply and the diesel crack have a correlation of −0.52: low cover comes
  with a wide margin.

## Gas storage forecast (real data)

`forecast/`, run by `cplat forecast`, which prints the forecast for the next EIA storage
report and writes `data/forecast_<week>.xlsx`, and shown on the Fundamentals tab.

The market's first guess at Thursday's storage report is the five-year average change
for that week. Weather moves gas demand most, so the model forecasts the miss against
that average from the week's weather.

- **Weather.** Daily heating and cooling degree days from NOAA, weighted by population
  over the contiguous US, summed Saturday to Friday as EIA's report week runs, and set
  against their five-year normal for that week.
- **Model.** Least squares of the miss on heating degree days against normal, cooling
  degree days against normal, and last week's miss, which carries supply and demand
  trends the weather does not. It is fitted on the five years of weeks before each
  forecast and refitted every week. The specification was fixed before any result was
  seen.
- **Timing.** Each forecast in the history is made on the Wednesday before its report,
  with storage through the previous week and degree days through the Friday, each day
  published two days later. A forecast made earlier counts days not yet published at
  their normal.
- **Next report.** The forecast, the five-year average, and how much of the difference
  is weather and how much is trend.

| Mean absolute error, bcf | All weeks | November–March | April–October |
|---|---|---|---|
| Model | 16.3 | 16.5 | 16.2 |
| Five-year average | 29.9 | 48.4 | 17.0 |
| Last week's miss again | 33.9 | 56.9 | 17.9 |

Over 517 weeks from January 2017, the model cuts the five-year average's error by 45%:
by two thirds in winter, when weather drives demand, and by only 5% in summer. It calls
the side of the five-year average the report lands on 76% of the time, and every year's
error is below the five-year average's. In the latest fit, each heating degree day
above normal draws about 2.0 bcf more from storage and each cooling degree day about
1.5 bcf. The largest misses are weeks the weather does not explain: the week after
Winter Storm Elliott (January 2023, 81 bcf), the first COVID lockdowns (April 2020, 57
bcf), and Winter Storm Uri (February 2021, 50 to 55 bcf). Its error leans one way for a
year at a time, by up to 19 bcf a week in 2019, as supply and demand trends shift.
Analysts' surveys use
regional weather, pipeline flows and power burn, and are usually much closer. This is a
transparent baseline, not a market-grade forecast.

**How it was checked**

- **Point in time.** Rerunning the forecast with data cut off on the Wednesday before
  25 random reports gives exactly the forecast in the history, with all seven days of
  weather known each time. Tests repeat this on synthetic data, check that a later
  report changes no earlier forecast, and that a Friday forecast knows five days of the
  week. One near-exact hit (−23.0 bcf forecast, −23 reported, for the week to 4 December
  2026) was checked for leakage: cutting the data off before that report gives the same
  forecast.
- **A synthetic world.** On storage built from synthetic weather (2 bcf per heating
  degree day, 1.5 per cooling one), the model recovers both and halves the five-year
  average's error.
- **The download.** Each NOAA file must be the requested product, population-weighted,
  with every date in the requested year and every value plausible. `check` flags a
  stale or missing day. NOAA revises recent days, and the revision log records them.
- Breaking the code on purpose in 18 places, four of them look-ahead errors, made the
  tests fail in all 18, after adding tests for four that first got through.

## Price analytics

`prices.py` and `rolls.py`, shown by `cplat prices`.

- **Returns without roll jumps.** Each future's last trading day is computed from the
  exchange's rule (NYMEX WTI, NYMEX Henry Hub, NYMEX NY Harbor ULSD, ICE Brent before
  and after its 2016 rule change), using the instrument's own sessions as business days. A return that would
  compare two contracts is dropped, as is any return involving a zero or negative price.
  ETF returns use the distribution-adjusted close.
- **Measures.** Returns over 1 day to 1 year and year to date, 20-day and 1-year
  annualized volatility, 52-week range, maximum drawdown, return correlations, the
  Brent–WTI spread, and the diesel crack (NY Harbor ULSD × 42 gallons − WTI, USD/bbl).
  Both spreads use EIA spot prices because the front-month futures often refer to
  different delivery months.

**How it was checked**

- Against single-contract prices, the computed rolls match the latest switches in the
  data: WTI on 23 Nov, Henry Hub on 27 Nov, and Brent on 2 Nov and 1 Dec 2026.
- In each of four periods from 2010 to 2026, WTI and Henry Hub volume jumps most on the
  computed first session after expiry, compared with the sessions around it.
- ULSD switches contracts on the first session after its last trading day (most recently
  1 Dec 2026). Its median move there is 1.3 times normal over 2010–2026, against 0.9–1.0
  on the four sessions before, and no expired price is repeated, so one session is dropped
  per roll.
- ULSD futures stay within 10% of NY Harbor spot except in squeezes on the physical
  market: May and October–November 2022, February 2014, March 2015 and January 2026.
  `check` lists those days as warnings.
- The Brent series behaves differently by period: in 2013–2018 it repeats the expired
  contract's price for one extra session. So two Brent sessions are dropped per roll,
  which costs one valid return per month since 2019.
- Since single contracts are stored (see Futures curves), `check` compares the two every
  day. On 11 December 2026 the source's continuous Brent moved to the March contract,
  three weeks before February's last trading day (31 December), so its return that day
  (−7.9%) includes a roll; February itself fell 6.0%. `check` reports it as a warning.

## Futures curves (real data)

`curves/`, run by `cplat curves`, which prints each future's curve and writes
`data/curves_<date>.xlsx`, and shown at the foot of the dashboard's Markets tab.

- **Data.** Settlements of the next 13 contract months of WTI, Brent, Henry Hub and NY
  Harbor ULSD, stored on every refresh with each contract's history back to its listing,
  and kept after the contract expires and the source stops serving it. EIA's daily
  settlements of the second and third contracts of WTI, Henry Hub and ULSD cover 2010 to
  5 April 2024. No free source the platform may use covers the second contract from
  then until the first stored contracts (October 2026), so that stretch is left blank.
  Brent's front end starts in November 2026; points further out reach back further,
  because today's contracts were already trading a year ago.
- **Which contract.** M1 is the front: the nearest contract whose last trading day, from
  the exchange's rule, has not passed. Its own settlement is used where stored, and the
  continuous price otherwise. A contract is not requested on its computed last trading
  day, which can be a session late around Good Friday.
- **Shape.** Contango or backwardation at the front (M2 against M1) and a year out (M13,
  the same calendar month, so gas's winter premium does not count as contango). Carry
  over 12 months is M1/M13 − 1: what a long position rolled each month earns in a year
  if the curve keeps its shape. The 12-month strip is the average of the first twelve.
- **Moves and spreads.** Today's curve against the same delivery months a week, a month,
  three months and a year ago. M1 minus M2, M3, M7 and M13; gas's March–April spread;
  and Brent minus WTI for the same delivery month, which the spot spread cannot give.

As of 11 December 2026:

| Future | Front (M1) | M13 | M13 vs front | Carry, 12 months | Front end | A year out |
|---|---|---|---|---|---|---|
| WTI, USD/bbl | 77.20 | 68.89 | −10.8% | +12.1% | Flat | Backwardation |
| Brent, USD/bbl | 84.77 | 73.16 | −13.7% | +15.9% | Backwardation | Backwardation |
| Henry Hub, USD/MMBtu | 3.971 | 4.590 | +15.6% | −13.5% | Backwardation | Contango |
| NY Harbor ULSD, USD/gal | 3.2193 | 2.8462 | −11.6% | +13.1% | Flat | Backwardation |

**What it shows.** Oil and diesel are in steep backwardation: if the curves kept their
shape, a long position rolled monthly would earn 12–16% a year from the roll alone. Gas
is the reverse a year out. January 2027 trades at $3.97, April at $2.50 once winter is
over, and January 2028 at $4.59, so a long position pays about 13% a year to roll.
Brent's premium to WTI narrows along the curve, from $8.22 for February 2027 delivery
to $4.82 for January 2028.

**The roll gap in the backtests.** The backtests step aside for four sessions around
each expiry (see Signal backtests). The backtest workbook's Roll gap sheet measures what
holding contract 2 through them would have added. Over July 2015 to December 2026,
contract 2's settlements are known for 76–77% of the 548 sessions each strategy skips.
Holding through them changes returns by between −2.7% and +2.3% a year and Sharpe ratios
by up to 0.2: diesel's stocks rule falls from 0.24 to 0.04 and gas's rises from 0.01 to
0.18. Long-only diesel falls from 0.49 to 0.34. None of these differs from zero: the largest
t-statistic of the gap's return is 1.7 (diesel's stocks rule, −2.7% a year), so the gap
adds noise rather than a bias, and no strategy comes close to evidence of an edge
either way.

**How it was checked**

- EIA's first contract matches the stored front month to the tick on 99.9% of WTI days
  and 99.97% of diesel days in 2010–2024, roll days included (gas differs only by EIA's
  three-decimal rounding). So EIA's second contract is the one after the stored front.
- Each stored front contract's settlement equals the continuous price on every session
  for WTI, gas and diesel, and on all but 11 December 2026 for Brent (above).
- Back months' closes change from day to day even on days with no recorded volume, so
  they are exchange settlements, not stale last trades.
- The rolled return on 18 and 21 March 2019 recomputed by hand from EIA's second
  contract matches the code exactly.
- Tests on hand-made data check the contracts requested around each future's last
  trading day, the front contract against the simulated desk's, which source each point
  comes from, the blank gap, the shape measures, moves of the same contract, spreads,
  Brent–WTI by month, the rolled returns before and after expiry, the point-in-time
  cutoff, and both new checks. Breaking the code on purpose in 42 places made the tests
  fail in all 42, after adding tests for eight that first got through.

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
  one colour on every chart, whatever is selected. Then the futures curves: each
  future's state a year out and its carry, its curve against a month and a year ago,
  its front end since 2010 with the gap left blank, calendar spreads, and Brent − WTI
  by delivery month.
- **Fundamentals.** Headline stocks and production against the five-year average. Any
  headline series against its shaded five-year range. Weekly and monthly snapshot tables,
  the weekly crude balance with its reconciliation to EIA, the weekly distillate balance
  with days of supply against its five-year range and the diesel crack, the gas storage
  forecast for the next report with its record against the five-year average, and the
  monthly gas balance.
- **Research.** The research note, then the three companies against the market. For any
  one: P/E, free-cash-flow yield, the benchmark price its share price implies, and its
  breakeven; earnings and cash flow per share across benchmark prices, with today's price,
  the implied price and the breakeven marked; the model against reported EBITDA year by
  year; the drivers, the split by product, past multiples, the data checks, and the same
  workbook as `cplat model` to download. Then its options around the next earnings: the
  implied earnings move against past ones, at-the-money volatility by expiry, the smile
  either side of earnings, the shares on past earnings days and the typical move around
  them, the term structure and skew, and the `cplat options` workbook.
- **Backtests.** How many of the nine strategies show evidence of an edge (none), the best
  Sharpe ratio against holding the same future, and all nine together. Each strategy's
  Sharpe ratio against the line a t-statistic of 2 would need, and growth of 1 for each
  signal on a chosen future against holding it. For any one strategy: its statistics and
  robustness, the position it held, and its latest decisions. Then every strategy, the
  robustness table, the latest signals, returns by calendar year, and the same workbook
  as `cplat backtest` to download. It follows the sidebar's cutoff, so the backtests can
  be rerun as of any earlier date.
- **Trades (simulated).** Orders, fill rate, traded value, and trades awaiting
  confirmation or with a failed settlement. Traded value by week and instrument, orders
  and allocations by lifecycle state, and the blotter, filtered by instrument, status and
  account. A trade lookup shows any order with its full audit trail in time order.
- **Execution (simulated).** Filled notional and costs against arrival, interval VWAP
  and shortfall, the share of orders that beat VWAP, and the outlier count. Costs by order
  type, instrument, broker, trader or order size, as a chart and a table. Each order's cost
  against its size relative to ADV, outliers ringed, and each instrument's volume by hour.
  The liquidity table, the outliers, and every order's costs, filtered by instrument and
  order type. Picking an order draws its day: the hourly bars, its fills, and the arrival,
  limit, interval VWAP and average prices, in exchange local time. The same workbook as
  `cplat execution` to download.
- **Risk (simulated).** Gross and net exposure, VaR against its limit, cumulative P&L
  with 60-day trends, limit breaches and rejected orders. VaR and expected shortfall
  against the limit and warning level, cumulative P&L and drawdown, and the VaR backtest
  with the days a loss went beyond VaR in red. Stress tests: VaR beside the worst loss in
  a historical replay and in a curve shock, against the daily loss limit; every scenario
  on the last close's positions with its limit checks; and for any one, its P&L by
  instrument, the desk's P&L through a replay or the shocked curve, and what it does to
  each instrument. Exposure per instrument at the last close
  against its net position limit. The alert log, filtered by stage, check and action, with
  breaches and rejections shaded, and the orders rejected at entry. Positions per account
  at any close, the limits, and the same workbook as `cplat risk` to download. Limits are
  read from the risk run, so the tab judges a run by the limits it was checked against.
  Below it, margin at the clearing broker: initial margin, the day's variation margin,
  the desk's call against the clearing broker's, disputed calls and open margin breaks.
  Initial margin by account over time, the last statement per account with disputes
  shaded, breaks by category and the open ones, every disputed call, the margin rates,
  and the same workbook as `cplat margin` to download.
- **Breaks (simulated).** Open breaks, those open over five days, the first-recon clean
  rate against each source, and open exceptions. Open items by day and breaks raised by
  category. Open items oldest first, shaded once stale. Picking any break shows its
  values on both sides, every version of the counterparty record behind it, and the
  trade's audit trail. Break rates by counterparty, aging, monthly trends, the engine
  check, and the same workbook as `cplat reconcile` to download.
- **Data quality.** Findings from the last `cplat check`, the latest download attempt
  and last success for every dataset, and the revision log.
- **Point in time.** A sidebar switch views markets, fundamentals and backtests as of an
  earlier date, using the same `as_of` rules as the command line. The other tabs always
  show the current state.

The Trades, Execution, Risk and Breaks tabs carry a "Simulated" banner, and say how to
create the data (`cplat simulate`, then `cplat reconcile` or `cplat risk`) when the store
has none.

![Research tab](docs/dashboard-research.png)

![Backtests tab](docs/dashboard-backtests.png)

![Risk tab](docs/dashboard-risk.png)

![Stress tests on the Risk tab](docs/dashboard-stress.png)

![Margin on the Risk tab](docs/dashboard-margin.png)

![Breaks tab](docs/dashboard-breaks.png)

![Fundamentals tab](docs/dashboard-fundamentals.png)

![Distillate on the Fundamentals tab](docs/dashboard-distillate.png)

![Gas storage forecast on the Fundamentals tab](docs/dashboard-forecast.png)

![Futures curves on the Markets tab](docs/dashboard-curves.png)

**How it was checked**

- Tests run the page headlessly (Streamlit's `AppTest`) on synthetic history: every tab
  renders, the as-of view hides later data, and an empty store offers a download and
  writes nothing until asked. On a simulated and reconciled store, the blotter follows
  its filters and picking an order or a break renders its detail; before
  reconciliation, the Breaks tab says what to run. The Execution and Risk tabs follow
  their controls, including an order that never filled, and before a risk run the Risk
  tab says what to run. The stress views agree with the risk workbook: a replay's path
  starts at zero and ends at its stored end, and its instruments add up to its worst
  point; picking a curve shock draws the shocked curve for the futures it moves. The
  margin section's tiles and chart agree with the stored
  margin run, and before one it says what to run.
- The desk views agree with their sources: weekly traded value sums to the blotter's
  notional, open items by day end at the stored open count, category counts add up to
  the breaks raised, and a corrected price break shows the wrong record and then its
  correction.
- The execution and risk views agree with their workbooks: group costs, outliers and the
  VaR backtest's exception days match `cplat execution` and `cplat risk`, positions on any
  day add up to that day's net value, and the rejected count is of orders, not alerts,
  since one order can fail two checks. An order's day is drawn in the exchange's own
  hours. A risk run made under different limits is shown against those limits, not the
  current config.
- The Backtests tab agrees with `cplat backtest`: its headline counts, Sharpe ratios and
  each growth curve's last point match the report, and an earlier cutoff gives a shorter
  window.
- The volatility chart's last point equals the price summary's 20-day volatility. The
  growth chart starts at 100 and carries a level across another market's holiday. Number
  formats and colours have their own tests.
- Each test was checked by breaking the code it covers: nine planted bugs in the first
  three tabs, all caught, and 21 in the Trades and Breaks code, of which 20 were caught.
  The other cannot change a result: it alters a number format that prices never reach.
  All 18 in the Execution and Risk code were caught, after adding tests for four that
  first got through.
- The rendered page was screenshotted and reviewed in a browser, and the browser console
  logged no errors.

## Trade blotter and lifecycle (simulated)

`trading/`, run by `cplat simulate` and shown by `cplat blotter`.

A simulated desk trades the four futures and three ETFs over the last six months of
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
- **Lifecycle.** Orders go NEW → PARTIALLY_FILLED → FILLED or CANCELLED, or are
  REJECTED at entry by a hard pre-trade check (see Risk). Each filled
  order is allocated to one to three accounts at its average price. Each allocation goes
  ALLOCATED → CONFIRMED → SETTLED (ETFs, delivery versus payment) or CLEARED (futures,
  at the clearing house). ETFs settle T+1 on US settlement days, which skip Columbus Day
  and Veterans Day, and T+2 before 28 May 2024.
- **Exceptions on purpose.** About 5% of confirmations arrive the next day, 1% never
  arrive, and 3% of ETF settlements fail and settle one to three days late. Reconciliation,
  below, has to find them.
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

## Reconciliation and exceptions (simulated)

`recon/`, run by `cplat reconcile`, which prints the results and writes
`data/recon_<date>.xlsx`.

Every day of the simulated desk is reconciled against two counterparty files. Both are
generated from the blotter with errors injected on purpose (`trading/statements.py`), and
stored as simulated.

- **The files.** Each broker confirms every allocation it executed, at the average price
  to 4 decimals. The custodian reports each ETF trade's settlement instruction and status:
  pending, failed or settled. A correction, status change or cancellation arrives as a new
  version, so each file can be read as it stood at any moment.
- **Injected errors.** About 3% of confirmations carry a wrong price, quantity, trade date,
  settlement date, account or side. The brokers differ: one makes half that rate, one two
  and a half times it. Some confirmations leave out the desk's reference, a few arrive
  twice, and now and then a broker books another client's trade to the desk. About 3% of
  custodian records are missing, or carry a wrong cash amount, quantity or settlement date,
  or report a status change late. Each is put right one to fifteen settlement days later,
  or is still open.
- **Daily cutoff.** Each recon day uses the files as received by 06:00 UTC the next
  morning. A confirmation that comes in later that day is a break for one day.
- **Matching.** On the desk's reference first. A record without one is matched on
  counterparty, account, instrument, side, trade date and quantity, one to one, nearest
  price first. Matched pairs are compared field by field: prices within 0.0001, which
  absorbs the brokers' rounding, cash within one cent, everything else exactly.
- **Categories.** A break is missing at the counterparty, not on the blotter, a duplicate,
  or a difference in one field: account, instrument, side, quantity, price, amount, trade
  date, settlement date or status. Separately, an *exception* is a problem both sides agree
  on: a failed settlement, or a trade still pending after its settlement date.
- **Break rates and aging.** A break keeps its ID while it is reported on consecutive
  recon days, and its age counts recon days to resolution, or to today. The workbook gives
  first-recon break rates, breaks per 100 trades by counterparty and category, open items
  by age, time to resolve, monthly trends, and every break with both sides' values. Open
  items older than five days are highlighted.

On the stored data with the default seed, 89.2% of 1,023 trades were clean on their first
broker recon, and 97.9% of 607 ETF trades on their first custodian recon. Half the 120
broker breaks were confirmations not in by the cutoff, and the median broker break was resolved
in one day. Field and record errors per 100 trades come out at 2.0, 5.7 and 9.1 for the
three brokers, in line with their simulated error rates of half, one and two and a half
times the base. The oldest open items are the confirmations the simulation never sends:
they age past 100 days, which is what an aging report is there to show.

**How it was checked**

- The simulation records every error it injects and when it was corrected. From that and
  the lifecycle events alone, `recon/check.py` works out which breaks a correct engine
  must report each day, and compares them with the engine's, break by break: category,
  trade, open day and resolve day. `cplat reconcile` prints the result. On the stored data,
  over six seeds at the default error rates and six at much higher rates, the engine
  reported all 5,548 expected breaks exactly, missed none and reported none without cause.
- The comparison is tested too: dropping one break and inventing another makes it report
  one missed and one without cause.
- Unit tests cover each rule on a few rows: tolerance edges, duplicates, unknown
  references, matching without a reference, missing records, settlement exceptions, a new
  version replacing the old at the exact moment it arrives, and break ages across gaps.
- Breaking the code on purpose in 23 places made the tests fail in 21. The other two
  changes cannot alter a result: one only differs for a record with no quantity, and the
  other only if a broker and the custodian shared a name.
- The workbook was rendered and reviewed.

## Execution quality (simulated orders)

`execution/`, run by `cplat execution`, which prints the results and writes
`data/execution_<date>.xlsx`.

Each simulated order that finished, filled or cancelled at the close, is measured against
benchmarks from the stored market data. Costs are in basis points of the benchmark, and
positive is a cost: bought above it, or sold below it.

- **Benchmarks.** Arrival: the open of the hourly bar the order arrived in. Interval
  VWAP: the volume-weighted typical price, (high + low + close) / 3, of the bars it worked
  in. Day VWAP over the day session, and the close.
- **Range position.** Where the average price sits in the high-low range of the bars it
  worked in: 0 the best price available, 1 the worst.
- **Implementation shortfall.** Cost against arrival on what filled, plus the move from
  arrival to the close on what did not, over the order's value at arrival. It prices the
  risk of not finishing.
- **Liquidity.** Participation in the market's volume over the same bars, order size
  against the average daily volume of the 20 sessions before, median hourly volume and
  range per instrument, and each instrument's volume by hour of the day.
- **Outliers.** Orders whose cost against interval VWAP, which takes out the market's own
  move, is more than 3.5 robust standard deviations from their instrument's median, or
  that took over 20% of the market's volume.
- **Breakdowns** by order type, instrument, broker, trader and size, weighted by notional.

On the stored data, 530 of 576 orders filled. Market orders traded about where the market
did: 2.0 bps better than interval VWAP, beating it 47% of the time, at a median range
position of 0.51, as expected from fills drawn evenly through each bar. Limit orders
filled 59% of their quantity but at 58.7 bps better than arrival and 30.0 bps better than
interval VWAP. Counting the move on what they missed, their shortfall was +5.3 bps against
−5.2 bps for market orders: the familiar trade-off between price and completion. The
three brokers differ only by noise, since the simulation gives them no skill. The desk's
orders were small: the median took 0.2% of the market's volume, the largest 8.7% (USO).
13 orders are flagged as outliers.

**How it was checked**

- Hand-made bars and orders test each benchmark, the cost sign for both sides, which bars
  an order worked in, average daily volume using only earlier sessions, the weighting of
  group results, and the outlier score on either side of its threshold.
- On a simulated desk, interval and day VWAP are recomputed directly from the stored
  hourly bars, and dollar costs from the individual fills. A fully filled order's
  shortfall equals its cost against arrival, and an unfilled one's equals the move to the
  close.
- Every average price lies inside the range of the bars it is judged against, and no limit
  order costs anything against arrival, since its limit sits at or below the arrival
  price for a buy. On the stored data the worst limit order is 2.2 bps better than
  arrival.
- Breaking the code on purpose in 22 places made the tests fail in all 22, after adding
  tests for eight that first got through.

## Risk and limits (simulated)

`risk/`, run by `cplat risk`, which prints the results and writes `data/risk_<date>.xlsx`.
Limits are in `config/limits.toml`. Every check that fires is one row in `risk_alerts`:
when, which check, what it applies to, the value, the limit, its use, the action
(REJECT, WARN or BREACH), and a sentence saying why.

- **Pre-trade, hard.** Order size per instrument, order value, and a 5% collar on limit
  prices against the last price. These need only the order, so the simulator runs them at
  entry and an order that fails is rejected and never sent. The limits sit above anything
  the desk normally trades. To exercise them, the simulation enters a few orders wrong on
  purpose, on a separate random stream so the rest of the desk is unchanged: a size with
  extra digits, or a limit price with a slipped decimal point.
- **Pre-trade, soft.** An order over 0.5% of 20-day average daily volume, and the desk's
  net position in the instrument after the order, against its limit. They warn and never
  block. Orders are replayed in arrival order using only the fills before each one.
- **Positions and P&L.** Each account's signed allocations per ETF or futures contract,
  marked at each day's close. Futures are held to their last trading day and closed at its
  close. Daily P&L is yesterday's position times the change in mark, plus today's trades
  from their price to the close.
- **Value at risk.** Historical simulation: today's exposure per instrument under each of
  the last 250 daily returns of real prices. VaR is the 1% loss, expected shortfall the
  average loss beyond the worst 2.5%. A backtest compares each day's VaR with the next
  day's P&L on positions held overnight, with Kupiec's test of the exception count.
- **End of day.** VaR, gross exposure, daily loss, net position per instrument, and the
  largest instrument's share of gross exposure. A warning from 80% of a limit, a breach
  beyond it.
- **Stress tests** (`risk/stress.py`, scenarios in `config/stress.toml`). Each close's
  positions under eight scenarios.
  - *Historical replays* apply real moves over a past window, one session at a time:
    WTI below zero (17–24 April 2020), the Texas freeze (5–24 February 2021), and the two
    weeks after Russia invaded Ukraine (23 February–16 March 2022).
    - Each futures position moves like the contract that held its place on the curve
      then. The front month moves like the front month, and the second like the second,
      from EIA's contract 2 and 3 settlements before April 2024.
    - On the session after an expiry, the front month's move is measured from that
      contract's price the day before, when it was the second month.
    - April 2020 is replayed in dollar price changes, because the expiring contract went
      from $18.27 to −$37.63 and a percentage move through zero means nothing. The other
      replays use percentage moves.
    - A move that cannot be measured like for like counts as none, and is reported. In
      2022 that is two Brent sessions at its roll, with no second contract stored.
  - *Curve shocks* move each contract by its place on the curve or its delivery month:
    - every curve up or down 20%;
    - the front month 15% one way and the 13th month 5% the other;
    - winter gas (December to March) up 30% and summer down 10%.

    USO and UNG move like the crude and gas front month, and XLE does not move.

  Each result is the desk's P&L at the replay's worst point and at its end, and the
  futures part, which is the variation margin due the next morning. It is shown as a
  multiple of that day's VaR, and checked against the daily loss limit and against the
  gross limit after the move.

On the stored data the simulator rejected five orders at entry, all of them the
deliberately bad ones: three oversized (one of them, 896 CL contracts, also over the $10m
value limit) and two with a slipped decimal. The replay of the same checks agrees order by
order. Soft checks logged 10 orders over 0.5% of ADV and 23 that took a desk position past
80% of its limit. At the close of 1 December the desk was $42.0m gross and $40.1m net
short, with a 1-day 99% VaR of $2.10m, 84% of its limit, and cumulative P&L of $5.56m. VaR
breached its limit on 16 days and gross exposure on 7. No day's loss on held positions
exceeded the previous day's VaR, against 1.3 expected; Kupiec's p-value of 0.11 does not
reject the model.

The stress tests show what VaR leaves out. On the worst-case scenario, the desk's loss was
above its VaR on every one of the 126 closes, with a median of 2.9 times VaR. It was
above the $1.25m daily loss limit on all but seven of them. The scenario that hurts most changes
with the book:

| Worst scenario | Closes |
|---|---|
| Russia replay | 56 |
| April 2020 replay | 26 |
| Curves up 20% | 26 |
| Curves down 20% | 16 |
| Winter gas | 2 |

The worst result was on 30 September 2026, when the desk was short 182 diesel
contracts. Replaying March 2022, when diesel rose 61% in two weeks, would have cost
$28.1m by 8 March. That is 6.2 times that day's VaR, $23.9m of it due as variation
margin. At the last close, 11 December, the desk was short crude and diesel. The Russia
replay was again the worst, at −$6.2m (4.6 times VaR). April 2020 would have made it
at least $2.3m.

The replays also say something about the markets. At the height of the Texas freeze,
March gas futures were up only 12%, though spot gas traded above $20. On the day WTI
went below zero, the second month fell $4.60 against the front month's $55.90.

**How it was checked**

- The daily P&L adds up exactly to the total worked out trade by trade, from each trade's
  price to its last mark ($5,557,025.33 on the stored data).
- Every injected bad order is rejected by the check it was built to fail, and nothing else
  is rejected. Running the simulation with and without bad orders gives identical trades.
  In the test data, where natural gas and diesel are priced near $50, ordinary NG and HO
  orders exceed the value limit and are rejected and never filled, as they should be.
- Each pre-trade position warning is recomputed from the fills before the order arrived.
  Each end-of-day warning and breach is checked against the daily numbers, and no alert
  appears where none is due.
- VaR and expected shortfall are tested on a known distribution, the scenario P&L on
  hand-made returns, and Kupiec's test against expected counts.
- Breaking the code on purpose in 26 places made the tests fail in all 26, after adding
  tests for eight that first got through.
- Stress tests: a replay's P&L is checked by hand against its cumulative moves, for
  futures in the front and second months and for ETFs, in dollars and in percent. A
  move across a roll is measured within one contract, and a percentage move to or from
  a negative price is left out. Curve shocks, ETFs that follow a future, and the shocked
  curve are checked against the scenario's definition. Doubling the positions doubles
  every result. Breaches and warnings change at the limit and at the warn-at share. Bad
  scenario files are refused. Breaking the stress code on purpose in 32 places made the
  tests fail in all 32, after adding tests for three that first got through.
- A change to a simulated table's definition rebuilds the simulated tables on the next
  run, as happened here when orders gained the REJECTED state; real data is untouched.

## Margin and the clearing broker (simulated)

`margin/`, run by `cplat margin`, which prints the results and writes
`data/margin_<date>.xlsx`.

All of the desk's futures clear through one clearing broker, which settles each account
in cash after every session. The desk works out what it expects to pay or receive, the
clearing broker sends its own statement overnight, and the two are reconciled before the
money moves.

- **Variation margin.** Each day's mark-to-market on an account's futures: positions held
  overnight times the change in settlement price, plus the day's trades from their price
  to the settlement. It is the same number as the futures P&L in the risk workbook.
  Positive is paid to the account.
- **Initial margin.** Open contracts at the close times a rate per contract. The
  exchange's rates are not in the free sources this project uses, so the rate is **an
  estimate**: the 99th percentile of absolute two-session price moves over the last 250
  sessions, at the latest price, rounded up to $100. Like an exchange, it reviews the
  rate on the first session of each month, from prices up to the day before.
- **The call.** The change in initial margin less variation margin, paid the next
  morning. Positive means the account pays.
- **The clearing broker's statement** (`margin/statement.py`). One line per account and
  contract each session: position, settlement price, variation margin, initial margin.
  It arrives between 01:00 and 05:00 UTC, before the 06:00 cutoff. It is built from the
  desk's own figures, with errors injected on purpose:
  - about 3% of lines are priced at the previous day's settlement, miss one of the day's
    trades (a give-up not yet claimed), or are left out and sent later;
  - on half the days a new margin rate starts, one future's lines keep the old rate;
  - now and then a line for another client's position is booked to one of the desk's
    accounts.

  Each error is put right one to fifteen settlement days later, or is still open.
- **Reconciliation.** It uses the trade reconciliation's engine (`recon/engine.py`). A
  line is identified by date, account and contract, which both sides know. Position and
  settlement price must match exactly, and cash to the cent. A wrong line stays a break
  until its correction arrives.
- **Calls.** The clearing broker's call is worked out from its own lines as they stood at
  the cutoff, and compared with the desk's. Calls more than a cent apart are disputed.

On the stored data, the desk held $3.7m of initial margin on average over 125 statement
dates. That is about 15% of its gross futures exposure. The peak was $7.5m on 11 November
2026.

In force from 1 December:

| Future | Initial margin per contract |
|---|---|
| WTI | $12,700 |
| Brent | $13,200 |
| Henry Hub | $10,400 |
| NY Harbor ULSD | $20,300 |

These are probably above the exchange's own rates. The year's large price moves sit in
the 250-session window, and the estimate gives no credit for offsetting positions.

The planted errors raised 83 breaks. A third of them were variation margin, mostly
alongside a wrong settlement price. The median break was resolved in three recon days.
The calls disagreed on 70 of 375 account-days: a median of $36,400, and up to $516,000
where a missing line took a large position's margin with it. A wrong line is often made
up in the next day's call, because the change in initial margin is measured from the
previous statement.

**How it was checked**

- Variation margin over the run adds up to the book's futures P&L, to the cent per
  line: $2,651,684.66 on the stored data.
- Over each account's run, the calls add up to the initial margin held at the end less
  the variation margin received. An account that closes out gets all of its margin back.
- From the injected errors alone, `margin/run.py` works out which breaks a correct
  reconciliation must raise each day. It then compares them with the ones raised, break
  by break: category, line, open day and resolve day. On the stored data, over six seeds
  at the default error rates and six at much higher ones, all 3,478 expected breaks were
  found exactly, none missed and none raised without a cause. A clean statement raises no
  break and no disputed call.
- The rate is tested on a known sample. A price jump on the review day leaves that
  month's rate unchanged, and a jump the day before changes only that month's rate.
- The formulas behind each wrong line are tested by hand. Corrections restore the desk's
  figures, and a stray position never lands on a contract the account holds.
- Breaking the code on purpose in 33 places made the tests fail in all 33, after adding
  tests for seven that first got through.
- The dashboard section was screenshotted and reviewed in a browser, and the browser
  console logged no errors.

## Equity-linked energy model (real data)

`equity/`, run by `cplat model`, which prints the results and writes
`data/model_<date>.xlsx`. Three listed companies (`config/catalog.toml`,
`[[companies]]`): an oil producer priced off WTI, a gas producer priced off Henry Hub,
and an LNG exporter. Nothing here is simulated. The one-page
[research note](docs/research-note.md) sets out a thesis and its risks from these
results, and the dashboard's Research tab shows both.

- **Filings.** `cplat refresh` pulls each company's financial facts from its 10-K and
  10-Q filings through the SEC's XBRL company-facts API, keeping only the tags the model
  uses. Each filing's value is stored as its own row, so a restatement sits beside the
  original; each year uses the latest 10-K that reports it. With `SEC_CONTACT` set, it
  also reads the latest 10-K's own XBRL file for what the API leaves out: sales and
  production by product. Share prices come from the same daily source as the futures.
- **Producers.** Drivers come from the latest full year: production, realization (sales
  per unit over the benchmark's average price that year), production tax, cash cost and
  depletion per unit, interest, tax rate, capex and the minority share of profit. Where
  the 10-K splits sales by product, each product has its own realization against its own
  benchmark: oil and NGL against WTI, gas against Henry Hub. Sales of other businesses,
  such as a gas producer's pipelines, are kept out of the price-driven part, and hedging
  gains booked inside revenue are removed.
- **LNG exporter.** It does not tag the volumes it sells, so its sales and EBITDA are
  fitted as straight lines against Henry Hub's annual average from 2020, after removing
  the marks on its long-term gas supply contracts. The fit's R² is reported, and set
  against how the stock actually moves with Henry Hub.
- **Forecast.** One year at today's front-month price with production flat: sales,
  EBITDA, earnings per share and free cash flow, and the same across a range of prices.
- **Against the market.** P/E, free-cash-flow yield and EV/EBITDA at the share price.
  The benchmark price at which free cash flow is zero, and at which it covers last year's
  dividend. The benchmark price the share price implies if the company traded at its own
  median EV/EBITDA over the last five year ends. And the stock's measured sensitivity to
  the benchmark (a regression of daily returns over a year) beside the model's.

On the stored data (share prices and front months of 8 December):

| | Oil producer (WTI $82.29) | Gas producer (Henry Hub $3.607) | LNG exporter |
|---|---|---|---|
| Drivers | By product: oil 99%, NGL 28% of WTI; gas 25% of Henry Hub | One realization: 90% of Henry Hub | Fitted: EBITDA $2.0bn + $1.5bn per $1 of Henry Hub, R² 0.70 |
| EPS / P/E | $22.66 / 8.0 | $2.94 / 17.4 | $16.67 / 19.4 |
| Free-cash-flow yield | 15.3% | 6.7% | 3.1% |
| Free cash flow breaks even at | $31.51 | $2.28 | $1.53 |
| Benchmark implied by the share price at its median multiple | $79.07, 4% below today | $3.42, 5% below today | $5.64, 56% above today |
| Share move per 1% benchmark move: model / market | 1.60% / 0.41% | 1.77% / 0.18% | 1.03% / 0.04% |

The producers trade below today's front month, and move far less with it than a lasting
change would justify. The LNG exporter's share price is unrelated to Henry Hub; its
valuation rests on contracted growth the filings' totals cannot show. The
[research note](docs/research-note.md) draws the conclusions.

**How it was checked**

- **Units in the filings.** Production is tagged inconsistently, so every figure is
  checked against the company's own sales: sales per unit must be a plausible share of
  the benchmark. On the real filings this caught three kinds of error. The oil producer
  tags barrels as thousands of barrels in every year from 2020 to 2025, and does the
  same with each product's volume in its 10-K. The gas producer's 2025 10-K gives
  production in two units that disagree by a factor of a thousand. A figure is rescaled
  only when exactly one power of a thousand fits, and every correction is listed.
- **Products add up.** Product volumes must add up to total production, and the
  by-product drivers must reproduce the year they came from exactly. On the stored data
  they do, to the dollar.
- **Share price history.** The price source adjusts old closes for splits and spin-offs,
  so a close times the shares reported then can be wrong. Each year is checked against
  the public float the company reported in its own 10-K. Run over the full history, it
  flags exactly the gas producer's 2016-2018 closes, adjusted for a 2018 spin-off. The
  last five year ends, which the model uses, all pass.
- **Backtest.** Each year's sales and EBITDA are predicted from the years before, given
  that year's actual price: the producers from the previous year's drivers, the LNG
  exporter from lines fitted to the earlier years. Median EBITDA errors are 11.9%,
  21.1% and 15.4%, against 27.2%, 53.5% and 38.8% for simply repeating last year's
  EBITDA.
- Tests build company-facts payloads and 10-K files from known drivers, so every
  driver, forecast, breakeven, multiple and implied price is checked against the
  numbers that made it. Breaking the code on purpose in 26 places in the first version,
  and 28 more in the product split, LNG model and Research tab, made the tests fail in
  all of them, after adding tests for eleven that first got through.

## Options around earnings (real data)

`equity/options.py`, run by `cplat options`, which prints the results and writes
`data/options_<date>.xlsx`. Same three companies. Nothing is simulated.

- **Quotes.** Nasdaq's public quote API gives each company's option chain as it stands:
  bids, asks, volume and open interest, but no history and no implied volatilities.
  `cplat refresh` stores the chain as one snapshot a trading day, so the history starts
  with the first refresh, on 11 December 2026, and grows with each run the source
  answers. The
  source labels one chain with the previous day's date even after a full session, so a
  snapshot is dated by when it was fetched, in New York time. Payoffs are discounted at
  the 13-week Treasury bill yield.
- **Implied volatility.** Each expiry's forward comes from put-call parity at strikes
  within 10% of the share price, so dividends are priced in without being forecast.
  Volatilities are Black's, on that forward, from the bid, the ask and the midpoint of
  out-of-the-money options only: puts below the forward, calls above. The listed options
  are American; out of the money the early-exercise premium is small, and it is ignored.
- **Smile and skew.** A quadratic in log-moneyness, fitted to the midpoint volatilities
  with each quote weighted by one over its bid-ask spread in volatility. At-the-money
  volatility is the fit at the forward. The 25-delta put and call volatilities are read
  off the fit, never beyond the quoted strikes, and the risk reversal is call less put.
  Expiries within three days, with too few quotes, or quoted wider than ±12 volatility
  points are left out and listed. On the real chains that removes most of the gas
  producer's weekly expiries, quoted ±16 to ±27 points wide.
- **Earnings dates.** The 8-Ks that report results (item 2.02), with the SEC's
  acceptance time. Two of the companies also file a short trading update weeks before
  their results under the same item, so only the last filing of each quarter is used,
  preferring one with the press release attached. The first session that can trade on
  the news is the filing day if the 8-K was accepted before the 4pm close, else the next
  session. Neither the SEC nor the quote source publishes the next date, so it is
  estimated: the release four quarters back plus 52 weeks, at the same time of day.
- **The earnings move.** The first expiry after earnings holds the earnings day's
  variance on top of the ordinary; the last one before holds only the ordinary. With the
  ordinary volatility assumed the same in both, the earnings day's variance is T_after ×
  (vol_after² − vol_before²). Its square root times √(2/π) is the expected size of the
  move. The range takes each expiry at its bid and its ask, the other one at the other.
- **Against history.** The share price move on each past earnings day, against the
  median ordinary day over the 60 sessions before it, and the median move by session
  from ten before earnings to ten after. Each stored snapshot is also measured against
  the next release as it then stood (the actual date, once known), so the implied move
  can be checked against the move that followed.

![Options on the Research tab](docs/dashboard-options.png)

On the quotes of 11 December 2026:

| | Oil producer | Gas producer | LNG exporter |
|---|---|---|---|
| Next earnings (estimated) | 23 Feb 2027 | 17 Feb 2027 | 25 Feb 2027 |
| At-the-money vol, 15 Jan → 19 Mar expiry | 33.4% → 34.4% | 30.8% → 32.9% | 29.6% → 32.4% |
| Implied earnings move (range at bid and ask) | 3.4% (0–12.5%) | 4.7% (0–7.9%) | 5.5% (2.5–7.3%) |
| Average move, last 12 releases | 2.1% | 2.8% | 3.3% |
| Median earnings day, last 12, in ordinary days | 1.9 | 2.7 | 3.5 |
| 25-delta risk reversal, 19 Mar expiry | −2.1% | −0.3% | −1.0% |

The options price each company's next earnings move at about 1.6 times its average over
the last three years. The quotes are too wide to establish that premium: each range
includes the past average. The June expiry, which holds two releases, is a cross-check.
For the LNG exporter its volatility of 32.4% is what the measured move predicts (32.5%);
for the oil producer it is lower (32.9% against 34.5%), so some of that company's March
volatility is not about earnings. Puts cost more than calls for all three, least for the
gas producer, where upside in gas is priced almost as heavily as downside. The LNG
exporter's earnings days are its biggest news, 3.5 ordinary days on the median, which
fits the [research note](docs/research-note.md): its value is in contracts and growth
disclosed at results, not in Henry Hub.

**How it was checked**

- Tests price option chains with Black's formula from a known smile, dividend yield and
  earnings move, and the view gives back the forward, the at-the-money and 25-delta
  volatilities, and the earnings move. Share prices carry planted moves on known 8-K
  dates. Other tests cover the source's response format, snapshot dates around the open
  and weekends, reaction days around the close, trading updates, and expiries that
  cannot be read.
- On the real data, volume checks the timing rule. On the reaction day it is a median
  1.7 to 1.9 times the usual, and higher than on the sessions either side in 63% to 81%
  of releases. The oil producer's earnings days are busy but its close-to-close moves on
  them are small, which is why its median move is not far above an ordinary day's. Breaking the code on purpose in 36 places made the tests fail in all
  of them, after adding tests for eight that first got through.

## Signal backtests (real data)

`backtest/`, run by `cplat backtest`, which prints the results and writes
`data/backtest_<date>.xlsx`, and shown on the dashboard's Backtests tab.

Three signals, each traded on crude (CL), gas (NG) and diesel (HO) futures: nine
strategies, compared over the same window, from July 2015 to December 2026. The five-year
average needs five years of history from 2010, which sets the start.

- **Signals.** *Stocks vs five-year average*: short when stocks are above it, long when
  below. *Weekly change vs normal*: the week's stock change against the five-year average
  change for that week, scaled by its trailing 52-week spread; long after a bigger draw
  or smaller build than normal. *12-month trend*: long after a rising year, short after a
  falling one. Only the sign is used, so nothing is fitted, and the rules were fixed
  before any result was seen.
- **No look-ahead.** A weekly report is used from its period end plus the series'
  release lag, a day after EIA usually publishes, at the close of the first session on or
  after that day. The trend is decided at each week's last session. A position earns from
  the next session.
- **Sizing.** Each position targets 10% annual volatility from the future's realized
  volatility over the 63 sessions to the decision, at most 3x capital.
- **Returns and the roll.** Front-month returns within one contract. Like the simulated
  desk, a position leaves each contract three sessions before its last trading day, and
  earns nothing on those sessions or the roll session after them. The Roll gap sheet
  measures what holding the next contract there would have added (see Futures curves).
- **Costs.** One tick of slippage plus 0.5 bp per unit traded, at most 10 bp, and each
  roll pays to sell one contract and buy the next.
- **Robustness.** Each Sharpe ratio again with no costs, double costs, acting a week
  late, and in each half of the window, against a long-only position in the same future
  sized and costed the same way.

| Strategy | Return a year | Sharpe | t-stat | Max drawdown | Long only: Sharpe | A week late | First half | Second half |
|---|---|---|---|---|---|---|---|---|
| CL stocks vs five-year average | −1.8% | −0.18 | −0.60 | −40% | 0.12 | −0.15 | −0.51 | 0.17 |
| CL weekly change vs normal | −0.4% | −0.04 | −0.12 | −35% | 0.12 | −0.39 | −0.04 | −0.03 |
| CL 12-month trend | 0.2% | 0.02 | 0.06 | −33% | 0.12 | 0.02 | −0.07 | 0.11 |
| NG stocks vs five-year average | 0.1% | 0.01 | 0.03 | −26% | −0.10 | 0.06 | 0.16 | −0.15 |
| NG weekly change vs normal | 0.8% | 0.08 | 0.27 | −23% | −0.10 | 0.26 | 0.33 | −0.18 |
| NG 12-month trend | −0.8% | −0.08 | −0.28 | −31% | −0.10 | −0.08 | 0.02 | −0.19 |
| HO stocks vs five-year average | 2.5% | 0.25 | 0.85 | −43% | 0.50 | 0.19 | −0.42 | 0.92 |
| HO weekly change vs normal | 0.4% | 0.04 | 0.14 | −30% | 0.50 | 0.07 | −0.17 | 0.25 |
| HO 12-month trend | 2.7% | 0.28 | 0.94 | −22% | 0.50 | 0.05 | 0.19 | 0.37 |
| All nine, equal weights | 0.4% | 0.10 | 0.35 | −14% | 0.24 | | | |

**What it shows.** None of the nine has an edge that survives scrutiny: every t-statistic
is below 1, and with nine strategies tested, even a t near 2 could appear by chance. The
two best, on diesel, mostly ride diesel itself. Diesel futures earned a Sharpe ratio of
0.50 just by being held, through years of backwardation. The stocks rule was long 71% of
the time, with a correlation of 0.56 to holding it, and its Sharpe ratio was −0.42 in
the first half and 0.92 in the second. The diesel trend falls from 0.28 to 0.05 when it
acts a week late. The weekly-change rules trade most, about 8 to 16 times capital a
year, and costs take up to 0.5% a year from them. A simple, public, weekly inventory
signal on front-month futures has not paid since 2015. That is the expected result for
rules this widely watched, and it is reported as found.

**How it was checked**

- **Point in time.** Rerunning the signals with data cut off at 40 random dates gives
  exactly the decisions the full run made by each date, for all nine strategies (360
  comparisons). Tests also check that a report changed after a decision, or a shock to
  returns from the next session, alters nothing up to that decision, including its size.
- **The roll.** Holding the front month to expiry first gave gas futures −58% since July
  2015, against −95% for the gas ETF (UNG). The gap sat almost entirely in each contract's
  last three sessions: expiring gas contracts squeeze, and the February 2022 contract rose
  46% on its last day. ETFs roll weeks earlier, and a desk would too. Leaving each
  contract three sessions before expiry gives −91% against UNG's −95%. Crude differs from
  the crude ETF (USO), which changed in 2020 to hold later months.
- Year by year, the futures earned less than the price rise in contango years (diesel
  +26% in 2016 against a 51% rise) and more in backwardation (+93% in 2022 against 43%),
  as a holder who rolls would.
- Tests on hand-made data check each signal's sign, when it is first used (holidays and
  two reports usable on one day included), the trend window and its minimum history,
  next-session timing, the volatility target and its cap, trade and roll costs, the
  sessions that earn nothing, the week-late variant, and every statistic. Breaking the
  code on purpose in 23 places, three of them look-ahead errors, made the tests fail in
  all 23, after adding tests for four that first got through.

## Weekly report

`weekly/`, written by `cplat report` to `data/site/index.html` (or `--out DIR`). One
static page on the week to the latest close. The weekday refresh publishes it to
[GitHub Pages](https://wkessler-oss.github.io/commodities-research-trade-ops/), so the
results can be read without cloning the repository or running anything.

![Weekly report](docs/weekly-report.png)

- **The week in brief.** One line per section, written from the numbers:
  - front-month moves;
  - each curve's shape one year out, and whether it changed;
  - the latest EIA week against the five-year average change for that week;
  - the next gas storage report's forecast;
  - which backtest signals changed;
  - the simulated desk's week;
  - the data checks.
- **Sections:**
  - prices;
  - futures curves, now against a week earlier;
  - EIA weekly stocks and flows against the five-year range;
  - the gas storage forecast and how past forecasts did;
  - what each backtest strategy holds now, against a week earlier;
  - the simulated desk: P&L, VaR, limit breaches, the stress tests at the last close,
    and the reconciliation breaks and disputed margin calls of the week;
  - the data checks.
- **The week.** It runs from the close seven days before the latest stored close to that
  close. The desk's breaks and margin calls for a close come from files received the next
  morning, so the latest close may have none yet.
- **The same numbers as elsewhere.** The page reads the store the day's steps have just
  written, through the dashboard's data functions, tables and charts. It recomputes
  nothing.
  - Tables are plain HTML.
  - Charts are drawn in the browser by Vega-Embed, loaded from a CDN at the versions the
    installed Altair writes. Without JavaScript, the tables still carry the figures.
- **Simulated stays labelled.** The desk section has a Simulated badge and says what is
  synthetic. The page's header says the market data is real and the desk is not.
- **Tests:**
  - the week's figures agree with the stored runs: P&L, VaR, limit breaches, stress
    tests, and breaks raised, resolved and open;
  - each signal's reading a week earlier is its decision at the start close;
  - the desk is the only section marked simulated, and it says so when there is no
    desk;
  - every chart is on the page, sized to its container;
  - text is escaped;
  - no table shows a missing value as text.

Publishing needs Pages turned on once in the repository's settings, with GitHub Actions
as the source.

## Automation

Two GitHub Actions workflows, in `.github/workflows/`.

- **Tests** (`ci.yml`). On every push and pull request: locked install, `ruff`, and the
  full test suite on Python 3.11, 3.12 and 3.13. Tests use no network.
- **Data refresh** (`refresh.yml`). Weekdays at 22:30 UTC, on demand, and when the
  pipeline's code changes. It runs `refresh`, `check`, `export`, `model`, `options`,
  `backtest`, `forecast` and `curves`, then `simulate`, `reconcile`, `execution`, `risk`
  and `margin` on the new prices, and last `report`, whose page it publishes to GitHub
  Pages. It writes the results to the run summary, and keeps the ten workbooks, the
  page and the logs as a run artifact
  for 30 days. Each run adds a day's option quotes to the stored snapshots when Nasdaq
  answers. A failed download or a control error fails the run, except for the option
  quotes: their source is unofficial, so a failure there is reported as a warning and
  the stored snapshots are kept. GitHub's default notifications email a failed run. The database is carried between runs in the Actions cache, so revisions
  are tracked run to run.

## Known limits

- Futures analytics use the front-month continuous series, **not back-adjusted**. Returns
  skip roll sessions instead, and those sessions count as zero in compounded returns.
  Price levels and 52-week ranges still contain roll jumps. If the source moves the
  series to the next contract early, as it did for Brent on 11 December 2026, that day's
  return includes a roll; `check` warns.
- The curve's front end (M2, M3) is blank from April 2024 until the stored contracts
  reach it in late 2026, and starts only in November 2026 for Brent. The stored history
  of single contracts grows by a day with each refresh.
- The price endpoint is unofficial and may change or rate-limit. Early Brent history has
  inconsistent and missing bars, which the controls flag.
- `as_of` uses conservative release lags and the *latest revision* of each value. It does
  not recover the figure as first published.
- Some futures bars, daily and hourly, carry a price but zero volume. Volume-weighted
  measures must exclude them.
- Roll dates past the last stored session assume weekdays other than US federal holidays
  are trading days. A missing session in the data shifts a computed roll date; the
  `missing_day` check flags such gaps.
- Backtests earn nothing for about four sessions a month around each roll. The Roll gap
  sheet measures what holding the next contract would have added, but only where its
  prices are stored (about three quarters of those sessions). Signals use EIA's latest
  revisions, not the weekly figures as first published.
- The storage forecast uses national weather, so a cold Northeast and a mild South can
  cancel, and it cannot see supply shocks or EIA's reclassifications between storage
  categories. It is not compared with analysts' consensus, which is not freely
  available.
- Coverage is US only. Distillate is the US total plus the East Coast; regional
  balances (PADDs 2–5) are not modeled.
- The dashboard is not hosted. It runs locally on a downloaded store.
- Simulated fills are drawn uniformly inside each hourly bar's range, so they carry no
  built-in market impact. Allocation, confirmation and settlement timings are stylized.
  Futures positions are not rolled or closed before expiry.
- The counterparty files are generated in a clean, fixed layout. Real files differ by
  counterparty and need parsing and normalizing first. Trades, settlements and the
  clearing broker's margin statements are reconciled, but not cash balances.
- Initial margin rates are estimates from price moves, not the exchange's. Unlike real
  margin, they give no credit for offsetting positions. Settlement prices are the
  front-month closes, and all futures clear through one clearing broker.
- Risk marks ETFs at their closing price, so a dividend shows as a loss, and positions
  carry no financing cost. Stress replays move contracts beyond the third month like
  the third, and Brent's later months like its front month before 2026, as no earlier
  settlements are stored. Curve shocks leave energy equities (XLE) unmoved, and no
  replay allows for the desk trading out during it. Pre-trade position limits warn but do not block, so the
  simulated order flow does not depend on them.
- Execution benchmarks use hourly bars, so an order that worked for minutes is compared
  with whole hours. Simulated fills have no market impact, so costs do not grow with size.
- A record with no reference and a wrong field matches no trade, so it shows as one trade
  missing and one unknown, not as a field break. Confirmations the simulation never sends
  are never chased, so they stay open to the end of the run.
- The company model compares itself with the share price, not with analysts' consensus,
  which is not freely available. It uses the front month, not the futures curve now
  stored, holds production flat, and leaves out hedges. Realization is one number per company,
  so a shift in product mix or regional basis shows up as model error.
- The split by product needs `SEC_CONTACT`, because the SEC's archive asks automated
  clients for a contact. The gas producer's 10-K splits production by product but not
  sales, so it keeps one realization. The LNG exporter tags no volumes at all, so its
  model is a fit to six annual results, and its slope mostly reflects the 2022 global
  gas spike rather than Henry Hub.
- Option quotes come from an unofficial API with no history, so implied volatility
  exists only from the first snapshot on. Since 17 December 2026 Nasdaq's API has refused
  automated connections, so no snapshot has been added after 16 December. The refresh
  tries it once a run, reports the failure as a warning, and skips the other companies;
  the options view uses the latest stored snapshot. Quotes taken after the close can be wide, and
  exchange holidays are not known, so a fetch on one is filed under that day. The listed
  options are American and are priced as European, out of the money only.
- The implied earnings move assumes the ordinary volatility is the same in the expiries
  either side of earnings. If volatility is priced higher in later months for other
  reasons, the move is overstated. The next earnings date is an estimate from the date a
  year earlier.
- The Actions cache is not permanent storage: GitHub evicts entries unused for 7 days,
  and turns off scheduled workflows in a repository with no activity for 60 days. Either
  way the next run downloads the full history again, but the revision log restarts, and
  the stored option snapshots, which the source cannot resend, are lost.

## Layout

```
config/catalog.toml            instruments and series
config/limits.toml             risk limits
config/stress.toml             stress scenarios
src/commodity_platform/
  ingestion/                   download and parse each source
  schema.sql, db.py            storage and revision tracking
  quality.py                   data controls
  queries.py                   read API for analytics and the dashboard
  fundamentals.py              five-year ranges; crude, gas and distillate balances
  rolls.py                     futures last trading days
  prices.py                    returns, volatility, correlation, spreads
  reports.py                   terminal tables and Excel export
  dashboard/                   Streamlit page (app.py), its data (data.py, desk.py,
                               research_view.py, backtest_view.py, curves_view.py,
                               tca_view.py, risk_view.py, margin_view.py), charts
                               and tables
  trading/                     simulated desk: contracts, lifecycle ledger, simulator,
                               counterparty files, blotter views
  recon/                       reconciliation engine, daily run, engine check, report
  execution/                   execution quality: costs, liquidity, outliers, report
  risk/                        limits, pre-trade checks, positions and P&L, VaR, stress
                               tests, alerts
  margin/                      margin rates, the desk's margin, the clearing broker's
                               statement, its reconciliation, report
  backtest/                    signal backtests: signals, engine, robustness, report
  forecast/                    gas storage forecast from degree days, and its report
  curves/                      futures curves: contract months, structure, spreads,
                               the backtests' roll gap inputs, and the report
  equity/                      company models: facts and data checks, drivers, report;
                               options view: implied vol, smile, earnings move, report
  weekly/                      the weekly report: its sections, and the HTML page
  workbook.py                  formatted Excel output for the operations reports
  cli.py                       cplat command
tests/
.github/workflows/             tests and scheduled data refresh
docs/                          research note, dashboard and weekly report screenshots
```
