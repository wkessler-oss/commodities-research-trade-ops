"""What the weekly report says, read from the store: highlights, tiles, tables and charts.

The week runs from the close seven days before the latest stored close to that close.
Market data, fundamentals, the storage forecast, the curves and the backtests are real.
The desk section is the simulated desk, and is marked as simulated wherever it appears.
Plain values and pandas frames, no HTML, so it is testable; `page` writes them out.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import altair as alt
import numpy as np
import pandas as pd

from ..backtest import report as backtest_report
from ..config import Catalog
from ..curves import curve
from ..curves import report as curves_report
from ..dashboard import backtest_view as bv
from ..dashboard import charts
from ..dashboard import data as dd
from ..dashboard import desk as dk
from ..dashboard import margin_view as mv
from ..dashboard import risk_view as rv
from ..forecast import report as forecast_report
from ..forecast import storage
from ..margin import report as margin_report
from ..risk import report as risk_report

SEASONAL = ["WCESTUS1", "NW2_EPG0_SWO_R48_BCF", "WDISTUS1"]    # charted against 5 years
SEASONAL_YEARS = 2
FORECAST_WEEKS = 52
RECENT = "3M"                       # window of the price and VaR charts
FINDINGS_SHOWN = 15
READING = {1.0: "Long", -1.0: "Short", 0.0: "Flat"}
SIMULATED = ("Simulated. Orders, fills, positions, counterparty files and the clearing "
             "broker's statements are synthetic, with errors injected on purpose. Prices "
             "and settlements are real.")


@dataclass
class Tile:
    label: str
    value: str
    note: str = ""


@dataclass
class Table:
    frame: pd.DataFrame
    title: str = ""
    caption: str = ""
    labels: dict[str, str] | None = None
    scale_by_row: bool = False


@dataclass
class Chart:
    chart: alt.TopLevelMixin
    title: str
    caption: str = ""


@dataclass
class Grid:
    """Blocks shown side by side on a wide screen, one under another on a narrow one."""

    blocks: list[Table | Chart]


@dataclass
class Section:
    key: str
    title: str
    intro: str = ""
    highlights: list[str] = field(default_factory=list)
    tiles: list[Tile] = field(default_factory=list)
    blocks: list[Table | Chart | Grid] = field(default_factory=list)
    simulated: bool = False


@dataclass
class Report:
    start: date            # the close the week's changes are measured from
    end: date              # the latest close
    generated: datetime
    sections: list[Section]

    @property
    def highlights(self) -> list[str]:
        return [h for s in self.sections for h in s.highlights]


# --- formatting -------------------------------------------------------------------------


def pct(value: float, digits: int = 1) -> str:
    return "–" if pd.isna(value) else f"{value:+.{digits}%}".replace("-", "−")


def signed(value: float, digits: int = 0, unit: str = "") -> str:
    if pd.isna(value):
        return "–"
    text = f"{value:+,.{digits}f}".replace("-", "−")
    return f"{text} {unit}".rstrip()


def usd(value: float, sign: bool = False) -> str:
    """$1.37m, $238k, $950; with `sign`, +$1.37m or −$238k."""
    if pd.isna(value):
        return "–"
    size = abs(value)
    if size >= 1e6:
        body = f"${size / 1e6:,.2f}m"
    elif size >= 1e3:
        body = f"${size / 1e3:,.0f}k"
    else:
        body = f"${size:,.0f}"
    if value < 0 and round(size) > 0:
        return f"−{body}"
    return f"+{body}" if sign and round(size) > 0 else body


def count(n: int, word: str, many: str | None = None) -> str:
    """1 break, 2 breaks; 1 breach, 2 breaches."""
    return f"{n} {word if n == 1 else many or word + 's'}"


def whole(values: pd.Series) -> list[str]:
    """Counts as text, with a dash where there is none, so a gap does not make them
    decimals."""
    return [str(int(v)) if pd.notna(v) else "–" for v in values]


def day(d: date | pd.Timestamp | str) -> str:
    """Fri 11 Dec."""
    d = pd.Timestamp(d)
    return f"{d:%a} {d.day} {d:%b}"


def in_week(dates: pd.Series | pd.Index, start: date, end: date) -> np.ndarray:
    """True for dates after the start close, up to and including the end close."""
    d = pd.to_datetime(pd.Series(dates))
    return ((d > pd.Timestamp(start)) & (d <= pd.Timestamp(end))).to_numpy()


def short(symbol: str) -> str:
    return dd.SHORT.get(symbol, symbol)


# --- real data --------------------------------------------------------------------------


def markets(snap: dd.Snapshot, catalog: Catalog, end: date) -> Section:
    s = Section("markets", "Prices")
    summary = snap.tables["Prices"]
    symbols = [i.symbol for i in catalog.instruments if i.symbol in summary.index]
    futures = [i.symbol for i in catalog.instruments
               if i.asset_class != "etf" and i.symbol in summary.index]
    for sym in symbols:
        row = summary.loc[sym]
        places = 3 if abs(row.close) < 10 else 2
        s.tiles.append(Tile(short(sym), f"{row.close:,.{places}f}",
                            f"{pct(row.ret_1w)} on the week · {row.unit}"))
    moves = [f"{short(sym)} {pct(summary.loc[sym].ret_1w)}" for sym in futures]
    if moves:
        s.highlights.append(f"Front-month futures on the week: {', '.join(moves)}.")
    s.intro = (f"Closes on {day(end)}. Futures are the front month; their returns skip the "
               "session after each expiry, so a roll is not counted as a move. ETFs use the "
               "distribution-adjusted close.")
    columns = ["name", "close", "unit", "ret_1w", "ret_1m", "ret_ytd", "ret_1y", "vol_20d",
               "pct_of_52w_range"]
    returns = {k: r for k, r in snap.returns.items() if k in symbols}
    last = max(r.index[-1] for r in returns.values())
    index = dd.return_indices(returns, dd.window_start(last, RECENT))
    scale = charts.symbol_scale([i.symbol for i in catalog.instruments], list(index.columns))
    s.blocks = [
        Table(summary[columns], scale_by_row=True,
              caption="Volatility: daily returns over the last 20 sessions, annualized. "
                      "Place in the 52-week range: 0% at the low, 100% at the high."),
        Chart(charts.lines(index, "Index", ",.1f", scale, axis_fmt=",.0f", date_fmt="%d %b"),
              "Growth of 100 over three months"),
    ]
    return s


def curves(snap: dd.Snapshot, start: date) -> Section:
    s = Section("curves", "Futures curves")
    c = snap.curves
    if c is None:
        s.intro = f"No curves: {snap.curves_error}."
        return s
    places = curves_report.decimals(c)
    rows, states, charts_ = [], [], []
    for sym, m in c.markets.items():
        shape = curve.structure(m)
        moved = curve.moves(m)
        front = moved.iloc[0]
        then = _state_on(m, pd.Timestamp(start))
        rows.append({
            "symbol": sym, "contract": front.contract,
            "price": _price(front.price, places[sym]),
            "chg_week_ago": _price(front.chg_week_ago, places[sym], sign=True),
            "ret_week": front.chg_week_ago / front.week_ago,
            "front_state": shape["front_state"], "state": shape["state"],
            "a_week_ago": then, "carry_12m": shape["carry_12m"],
        })
        change = f" (from {then.lower()})" if then not in (shape["state"], "Unknown") else ""
        states.append(f"{short(sym)} {shape['state'].lower()}{change}")
        wide = moved.set_index("delivery")[["price", "week_ago"]].rename(
            columns={"price": f"{day(m.last)}", "week_ago": "A week earlier"})
        scale = charts.with_benchmark(list(wide.columns), "A week earlier")
        charts_.append(Chart(
            charts.forward_curve(wide, m.inst.unit, f",.{places[sym]}f", scale),
            f"{short(sym)}, {m.inst.unit}"))
    s.highlights.append("Curves one year out: " + ", ".join(states) + ".")
    s.intro = ("Each contract month's settlement. One year out compares the 13th month "
               "with the front, so gas's winter premium cancels. Carry: what a long "
               "position rolled monthly earns in a year if the curve keeps its shape.")
    spreads = curves_report.spreads(c)
    spreads["spread"] = spreads.spread.str.replace(" (end of winter)", " end of winter",
                                                   regex=False)
    spreads["change"] = spreads.today - spreads.week_ago
    for column, sign in (("today", False), ("week_ago", False), ("change", True)):
        spreads[column] = [_price(v, places[sym], sign) for v, sym in
                           zip(spreads[column], spreads.symbol, strict=True)]
    s.blocks = [
        Table(pd.DataFrame(rows), labels={
            **curves_report.LABELS, "contract": "Front contract",
            "chg_week_ago": "Change on the week", "ret_week": "Change, %",
            "state": "One year out", "a_week_ago": "A week earlier"}),
        Grid(charts_),
        Table(spreads[["symbol", "spread", "unit", "today", "week_ago", "change"]],
              "Calendar spreads, front minus later month",
              "Positive in backwardation. Each on its own session's curve, so the contracts "
              "change at a roll.",
              labels={**curves_report.LABELS, "change": "Change on the week"}),
    ]
    return s


def _price(value: float, places: int, sign: bool = False) -> str:
    if pd.isna(value):
        return "–"
    return f"{value:{'+' if sign else ''},.{places}f}".replace("-", "−")


def _state_on(m: curve.Market, when: pd.Timestamp) -> str:
    """The curve's state one year out at the last session on or before `when`."""
    session = curve._on_or_before(m.front.index, when)
    if session is None:
        return "Unknown"
    points = curve.curve_on(m, session)
    if len(points) < 13:
        return "Unknown"
    return curve.state(points.iloc[12] / points.iloc[0] - 1)


def fundamentals(snap: dd.Snapshot, catalog: Catalog) -> Section:
    s = Section("fundamentals", "EIA weekly stocks and flows")
    weekly = snap.tables["Weekly snapshot"]
    if weekly.empty:
        s.intro = "No weekly fundamentals stored."
        return s
    meta = {x.series_id: x for x in catalog.series}
    for sid in [x for x in dd.HEADLINE if x in weekly.index]:
        row = weekly.loc[sid]
        s.tiles.append(Tile(row["name"], f"{row.value:,.0f} {row.unit}",
                            f"{signed(row.change, unit=row.unit)} on the week · "
                            f"{pct(row.vs_avg_pct)} vs 5y avg"))
    week = weekly.period.max()
    parts = []
    for sid, label in (("WCESTUS1", "crude stocks"), ("NW2_EPG0_SWO_R48_BCF", "gas storage"),
                       ("WDISTUS1", "distillate stocks")):
        if sid in weekly.index:
            row = weekly.loc[sid]
            parts.append(f"{label} {signed(row.change, unit=row.unit)} (five-year average "
                         f"for the week {signed(row.avg_5y_change, unit=row.unit)}), "
                         f"{_vs_average(row.vs_avg_pct)}")
    if parts:
        s.highlights.append(f"EIA, week to {day(week)}: " + "; ".join(parts) + ".")
    s.intro = (f"The latest weekly reports, for the week to {day(week)}. Five-year figures "
               "use the same calendar date in each of the previous five years. On the "
               "charts, shaded: the lowest to highest value on that date in those years; "
               "dashed: their average.")
    columns = ["name", "period", "unit", "value", "change", "avg_5y_change", "vs_year_ago",
               "vs_avg", "vs_avg_pct"]
    seasonal = []
    for sid in SEASONAL:
        if sid not in snap.seasonal:
            continue
        frame, unit = snap.seasonal[sid]
        recent = frame[frame.index > frame.index[-1] - pd.DateOffset(years=SEASONAL_YEARS)]
        seasonal.append(Chart(charts.seasonal(recent, unit, meta[sid].name),
                              f"{meta[sid].name}, {unit}"))
    s.blocks = [
        Table(weekly[columns].reset_index(drop=True), scale_by_row=True,
              labels={"avg_5y_change": "5y avg change"}),
        Grid(seasonal),
    ]
    return s


def _vs_average(share: float) -> str:
    if pd.isna(share):
        return "no five-year average"
    side = "above" if share > 0 else "below"
    return f"{abs(share):.1%} {side} the five-year average"


def forecast(snap: dd.Snapshot) -> Section:
    s = Section("forecast", "Gas storage forecast")
    fc = snap.forecast
    if fc is None:
        s.intro = f"No forecast: {snap.forecast_error}."
        return s
    acc = storage.accuracy(fc.history).set_index(["method", "season"])
    model_mae = acc.loc[("Model", "All weeks"), "mae"]
    naive_mae = acc.loc[("Five-year average", "All weeks"), "mae"]
    last = fc.history.iloc[-1]
    last_week = fc.history.index[-1]
    n = fc.next_week
    if n is not None:
        s.tiles += [
            Tile(f"Next report, week to {day(n['week'])}", signed(n["forecast"], unit="bcf"),
                 f"due {day(n['report_day'])} · {n['weather_days']} of 7 days of weather"),
            Tile("Five-year average for that week", signed(n["avg_5y_change"], unit="bcf"),
                 f"weather {signed(n['weather_effect'], unit='bcf')} against it"),
        ]
        s.highlights.append(
            f"Gas storage: the weather model expects {signed(n['forecast'], unit='bcf')} for "
            f"the week to {day(n['week'])}, reported {day(n['report_day'])}, against a "
            f"five-year average of {signed(n['avg_5y_change'], unit='bcf')}.")
    s.tiles += [
        Tile(f"Last report, week to {day(last_week)}", signed(last.actual, unit="bcf"),
             f"model {signed(last.forecast, unit='bcf')} · five-year average "
             f"{signed(last.avg_5y_change, unit='bcf')}"),
        Tile("Typical miss", f"{model_mae:.0f} bcf",
             f"five-year average misses by {naive_mae:.0f} bcf"),
    ]
    s.intro = ("Next week's change in Lower-48 working gas from heating and cooling degree "
               "days against normal, fitted on the five years before each week. Each past "
               "forecast was made the Wednesday before its report. Real data: EIA and NOAA.")
    lines = dd.forecast_lines(fc, FORECAST_WEEKS)
    labels = {**forecast_report.LABELS, "all_weeks": "All weeks", "withdrawal": "Nov-Mar",
              "injection": "Apr-Oct"}
    s.blocks = [
        Grid([
            Chart(charts.lines(lines, "Weekly change, bcf", "+,.0f",
                               charts.with_benchmark(list(lines.columns),
                                                     "Five-year average"), zero=True),
                  "Actual, forecast and five-year average, last year"),
            Table(dd.forecast_accuracy(fc), "Mean absolute error, bcf",
                  f"Over {len(fc.history)} weeks from {fc.history.index[0]:%b %Y}.",
                  labels=labels),
        ]),
        Table(dd.forecast_recent(fc, 6), "Latest weeks", labels=labels),
    ]
    return s


def signals(b: bv.Backtests, start: date) -> Section:
    s = Section("signals", "Signal backtests")
    if b.error:
        s.intro = f"No backtests: {b.error}."
        return s
    latest = b.sheets["Latest signals"].copy()
    before = {}
    for strategy in b.bt.strategies:
        d = strategy.decisions[strategy.decisions.index <= pd.Timestamp(start)]
        before[strategy.name] = (READING.get(float(d.reading.iloc[-1]), "–")
                                 if len(d) else "–")
    latest.insert(latest.columns.get_loc("reading") + 1, "a_week_ago",
                  latest.strategy.map(before))
    changed = latest[(latest.reading != latest.a_week_ago) & (latest.a_week_ago != "–")]
    if len(changed):
        names = ", ".join(f"{r.strategy} to {r.reading.lower()}"
                          for r in changed.itertuples())
        s.highlights.append(f"Signals: {len(changed)} of {len(latest)} changed this week: "
                            f"{names}.")
    else:
        s.highlights.append(f"Signals: none of the {len(latest)} changed this week.")
    h = bv.headline(b)
    s.tiles = [
        Tile("Window", f"{h['years']:.1f} years", f"{day(h['start'])} {h['start']:%Y} to "
                                                   f"{day(h['end'])} {h['end']:%Y}"),
        Tile("With evidence of an edge", f"{h['evidence']} of {h['strategies']}",
             f"t-statistic of {bv.T_EVIDENCE:g} or more"),
        Tile("Best Sharpe ratio", f"{h['best_sharpe']:+.2f}".replace("-", "−"), h["best"]),
        Tile("All nine together", f"{h['all_sharpe']:+.2f} Sharpe".replace("-", "−"),
             f"{pct(h['all_return'])} a year"),
    ]
    s.intro = ("Three signals on each of three futures, on real data: EIA stocks against "
               "the five-year average, the weekly change against normal, and the 12-month "
               "trend. Each report is used only from the first close after it was "
               "published; returns are net of costs, each strategy sized to 10% "
               "volatility.")
    bars = bv.sharpe_bars(b)
    markets = list(dict.fromkeys(bars.market))
    scale = charts.symbol_scale(markets, markets)
    summary = b.sheets["Summary"]
    single = summary[summary.market != "All"]
    s.blocks = [
        Table(latest[["strategy", "reading", "a_week_ago", "position", "detail_is", "detail",
                      "session"]], "What each strategy holds now",
              labels={**backtest_report.LABELS, "a_week_ago": "A week earlier"}),
        Chart(charts.sharpe_bars(bars, scale, h["evidence_sharpe"]),
              "Sharpe ratio by strategy",
              f"Dashed: a t-statistic of ±{bv.T_EVIDENCE:g} over the window."),
        Table(single[["strategy", "ann_return", "sharpe", "t_stat", "max_drawdown",
                      "long_only_sharpe"]], "Over the whole window",
              labels=backtest_report.LABELS),
    ]
    return s


def quality(snap: dd.Snapshot) -> Section:
    s = Section("quality", "Data checks")
    findings, fresh = snap.findings, snap.freshness
    errors = int((findings.severity == "error").sum())
    warnings = len(findings) - errors
    failed = int((fresh.last_attempt == "failed").sum()) if len(fresh) else 0
    ran = (snap.check_ran_at or "never").replace("T", " ").rstrip("Z")
    s.tiles = [Tile("Last check", ran[:10], f"{ran[11:16]} UTC" if snap.check_ran_at else ""),
               Tile("Errors", f"{errors}"), Tile("Warnings", f"{warnings}"),
               Tile("Failed downloads", f"{failed}", "latest attempt per dataset")]
    s.highlights.append(f"Data checks: {count(errors, 'error')} and "
                        f"{count(warnings, 'warning')} at the last check; "
                        f"{count(failed, 'failed download')}.")
    s.intro = ("`cplat check` runs after each refresh: staleness, gaps, price ranges, "
               "outliers, futures against spot, components against totals, and each front "
               "month against its contract's own settlement. Errors mean downstream numbers "
               "cannot be trusted; warnings are unusual but possibly real. Stored data is "
               "never altered.")
    summary = dd.findings_summary(findings)
    if len(summary):
        more = len(summary) - FINDINGS_SHOWN
        s.blocks = [Table(summary.head(FINDINGS_SHOWN), "Findings from the last check",
                          f"{more} more in the dashboard." if more > 0 else "")]
    return s


# --- simulated desk ---------------------------------------------------------------------


def desk(conn: sqlite3.Connection, start: date, end: date) -> Section:
    s = Section("desk", "Simulated desk: risk, breaks and margin", simulated=True)
    d = dk.load(conn)
    r = rv.load(conn)
    if d is None or r is None:
        s.intro = ("No simulated desk in the store. `cplat simulate`, `cplat reconcile`, "
                   "`cplat risk` and `cplat margin` build it.")
        return s
    m = mv.load(conn)
    s.intro = SIMULATED
    daily = rv.daily(r)
    week = daily[in_week(daily.index, start, end)]
    last = daily.iloc[-1]
    limits = r.limits
    alerts = r.stored["alerts"]
    breaches = alerts[(alerts.stage == "END_OF_DAY") & (alerts.action == "BREACH")]
    breaches = breaches[in_week(breaches.date, start, end)]
    stress = r.sheets["Stress tests"]           # the last close's positions only
    b = d.recon["breaks"] if d.recon is not None else None
    s.tiles = [
        Tile("P&L on the week", usd(week.pnl.sum(), sign=True),
             f"{count(len(week), 'close')} · cumulative {usd(last.cum_pnl, sign=True)}"),
        Tile("VaR 99%, 1 day", usd(last.var_99),
             f"{last.var_99 / limits.var_99:.0%} of limit at {day(daily.index[-1])}"),
        Tile("Gross exposure", usd(last.gross_value),
             f"{last.gross_value / limits.gross:.0%} of limit"),
        Tile("Limit breaches this week", f"{len(breaches)}",
             f"end of day, on {count(breaches.date.nunique(), 'close')}"),
    ]
    breached = count(len(breaches), "end-of-day limit breach", "end-of-day limit breaches")
    highlight = (f"Simulated desk: P&L {usd(week.pnl.sum(), sign=True)} on the week; VaR "
                 f"{usd(last.var_99)} at the last close ({last.var_99 / limits.var_99:.0%} "
                 f"of limit); {breached}")
    if len(stress):
        worst = stress.loc[stress.pnl_worst.idxmin()]
        s.tiles.append(Tile("Worst stress test", usd(worst.pnl_worst, sign=True),
                            f"{worst.scenario} · {worst.var_multiple:.1f}× VaR"))
        highlight += (f"; worst stress test {worst.scenario}, "
                      f"{usd(worst.pnl_worst, sign=True)}")
    by_day = week[["pnl", "cum_pnl", "gross_value", "var_99"]].copy()
    by_day["var_use"] = by_day.var_99 / limits.var_99
    by_day["breaches"] = [int((pd.to_datetime(breaches.date) == t).sum())
                          for t in by_day.index]
    if b is not None:
        recon = d.recon["daily"].groupby("recon_date")[["opened", "resolved"]].sum()
        recon.index = pd.to_datetime(recon.index)
        by_day = by_day.join(recon.rename(columns={"opened": "breaks_raised",
                                                   "resolved": "breaks_resolved"}))
        raised = b[(b.kind == "break") & in_week(b.opened_on, start, end)]
        resolved = b[(b.kind == "break") & in_week(b.resolved_on, start, end)]
        h = dk.break_headline(d)
        s.tiles.append(Tile("Reconciliation breaks", f"{h['open_breaks']} open",
                            f"{len(raised)} raised, {len(resolved)} resolved this week"))
        highlight += (f"; {count(len(raised), 'reconciliation break')} raised and "
                      f"{len(resolved)} resolved, {h['open_breaks']} open")
    if m is not None:
        calls = margin_report.desk_daily(m.stored)
        calls = calls.set_index(pd.to_datetime(calls.date))[["call", "fcm_call"]]
        by_day = by_day.join(calls)
        disputed = m.sheets["Disputed calls"]
        disputed = disputed[in_week(disputed.date, start, end)]
        s.tiles.append(Tile("Disputed margin calls", f"{len(disputed)}",
                            "account-days this week the two calls differed"))
        highlight += f"; {count(len(disputed), 'disputed margin call')}"
    s.highlights.append(highlight + ".")
    for column in ("breaches", "breaks_raised", "breaks_resolved"):
        if column in by_day:
            by_day[column] = whole(by_day[column])
    by_day.index = by_day.index.date
    labels = {**risk_report.LABELS, "call": margin_report.LABELS["call"],
              "fcm_call": margin_report.LABELS["fcm_call"], "breaches": "Limit breaches",
              "breaks_raised": "Breaks raised", "breaks_resolved": "Breaks resolved"}
    s.blocks = [
        Table(by_day.rename_axis("date"), "The week, close by close",
              "Breaks: against the brokers' confirmations and the custodian's "
              "settlements. Margin calls: positive, the desk pays, the next morning. Both "
              "come from files received the morning after the close, so the latest close "
              "may have none yet.",
              labels=labels),
    ]
    if len(stress):
        s.blocks.append(Table(
            stress[["scenario", "pnl_worst", "worst_on", "futures_worst", "var_multiple",
                    "daily_loss_use", "gross_use", "action"]],
            f"Stress tests on the positions at the close of {day(stress.date.iloc[0])}",
            "Historical replays move each position like the contract that held its place "
            "on the curve then; curve shocks move each contract month by a set amount. "
            "Loss / VaR: how many times the day's VaR the loss would be.",
            labels=labels))
    if b is not None:
        s.blocks.append(_breaks_by_category(b, start, end))
    recent = rv.var_lines(r)
    recent = recent[recent.index >= dd.window_start(recent.index[-1], RECENT)]
    s.blocks.append(Chart(
        charts.lines_with_limit(recent, "USD", "$,.0f",
                                charts.named_scale(list(recent.columns)), limits.var_99,
                                limits.warn_at * limits.var_99, date_fmt="%d %b"),
        "VaR against its limit, three months",
        f"Dashed: the limit (red) and the warning level, {limits.warn_at:.0%} of it (grey)."))
    return s


def _breaks_by_category(b: pd.DataFrame, start: date, end: date) -> Table:
    b = b[b.kind == "break"]
    frame = pd.DataFrame({
        "raised": b[in_week(b.opened_on, start, end)].groupby("category").size(),
        "resolved": b[in_week(b.resolved_on, start, end)].groupby("category").size(),
        "open_now": b[b.status == "OPEN"].groupby("category").size(),
    }).fillna(0).astype(int)
    frame = frame[frame.sum(axis=1) > 0].sort_values(["open_now", "raised"], ascending=False)
    frame.index = [dk.label(c) for c in frame.index]
    return Table(frame.rename_axis("category"), "Reconciliation breaks by category",
                 "" if len(frame) else "No breaks raised, resolved or open.",
                 labels={"category": "Category", "raised": "Raised this week",
                         "resolved": "Resolved this week", "open_now": "Open now"})


# --- the report -------------------------------------------------------------------------


def window(snap: dd.Snapshot) -> tuple[date, date]:
    """The week: from the close seven days before the latest close, to that close."""
    dates = snap.tables["Prices"].date
    if dates.empty:
        raise ValueError("No prices stored. Run `cplat refresh`.")
    end = date.fromisoformat(str(dates.max()))
    return end - timedelta(days=7), end


def build(conn: sqlite3.Connection, catalog: Catalog, generated: datetime) -> Report:
    if conn.execute("SELECT 1 FROM daily_bars LIMIT 1").fetchone() is None:
        raise ValueError("No prices stored. Run `cplat refresh`.")
    snap = dd.load(conn, catalog, None)
    start, end = window(snap)
    sections = [
        markets(snap, catalog, end),
        curves(snap, start),
        fundamentals(snap, catalog),
        forecast(snap),
        signals(bv.load(conn, catalog, None), start),
        desk(conn, start, end),
        quality(snap),
    ]
    return Report(start, end, generated, sections)
