"""Streamlit dashboard: markets, fundamentals, research on listed energy companies, the
simulated desk with its execution quality, risk and reconciliation, and data quality.
Run with `cplat dashboard`.

It reads the same SQLite store as the command line and never changes stored data, except
for the first-run download offered when the store is empty. The Trades, Execution, Risk
and Breaks tabs show simulated trades and are labeled as such.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from commodity_platform import db, quality
from commodity_platform.backtest import report as backtest_report
from commodity_platform.config import db_path, load_catalog
from commodity_platform.curves import report as curves_report
from commodity_platform.dashboard import backtest_view as bv
from commodity_platform.dashboard import charts, tables
from commodity_platform.dashboard import curves_view as cvv
from commodity_platform.dashboard import data as dd
from commodity_platform.dashboard import desk as dk
from commodity_platform.dashboard import margin_view as mv
from commodity_platform.dashboard import research_view as rs
from commodity_platform.dashboard import risk_view as rv
from commodity_platform.dashboard import tca_view as tv
from commodity_platform.equity import options_report
from commodity_platform.equity import report as equity_report
from commodity_platform.execution import report as exec_report
from commodity_platform.execution import tca
from commodity_platform.forecast import report as forecast_report
from commodity_platform.forecast import storage as fs
from commodity_platform.ingestion.runner import refresh
from commodity_platform.margin import rates as margin_rates
from commodity_platform.margin import report as margin_report
from commodity_platform.recon import report as recon_report
from commodity_platform.risk import report as risk_report
from commodity_platform.risk import stress
from commodity_platform.risk import var as risk_var

# Short labels for the price tiles; the full name is in each tile's help.
SHORT = {"CL": "WTI", "BZ": "Brent", "NG": "Henry Hub gas", "HO": "NY Harbor diesel",
         "USO": "Crude ETF (USO)",
         "UNG": "Gas ETF (UNG)", "XLE": "Energy equities (XLE)"}
HEADLINE = ["WCESTUS1", "W_EPC0_SAX_YCUOK_MBBL", "NW2_EPG0_SWO_R48_BCF", "WDISTUS1",
            "WCRFPUS2"]
BALANCE_WEEKS, BALANCE_MONTHS = 8, 12
SIMULATED = ("**Simulated.** Orders, fills, allocations, confirmations, settlements and "
             "counterparty files are synthetic, made by `cplat simulate`. Every price is real "
             "market data.")


@st.cache_data(show_spinner="Computing analytics...", max_entries=8)
def snapshot(path: str, modified: float, as_of: date | None) -> dd.Snapshot:
    """Cached per store version (file modification time) and cutoff date."""
    conn = dd.connect_read_only(Path(path))
    try:
        return dd.load(conn, load_catalog(), as_of)
    finally:
        conn.close()


@st.cache_data(show_spinner="Reading the simulated desk...", max_entries=4)
def desk_snapshot(path: str, modified: float) -> dk.Desk | None:
    conn = dd.connect_read_only(Path(path))
    try:
        return dk.load(conn)
    finally:
        conn.close()


@st.cache_data(show_spinner=False, max_entries=2)
def recon_workbook(path: str, modified: float) -> bytes:
    return dk.workbook(desk_snapshot(path, modified), datetime.now(UTC))


@st.cache_data(show_spinner="Running the company models...", max_entries=4)
def research_snapshot(path: str, modified: float) -> rs.Research | None:
    conn = dd.connect_read_only(Path(path))
    try:
        return rs.load(conn, load_catalog())
    finally:
        conn.close()


@st.cache_data(show_spinner=False, max_entries=2)
def research_workbook(path: str, modified: float) -> bytes:
    return rs.workbook(research_snapshot(path, modified), datetime.now(UTC))


@st.cache_data(show_spinner=False, max_entries=2)
def options_workbook(path: str, modified: float) -> bytes:
    return rs.options_workbook(research_snapshot(path, modified), datetime.now(UTC))


@st.cache_data(show_spinner="Running the signal backtests...", max_entries=4)
def backtest_snapshot(path: str, modified: float, as_of: date | None) -> bv.Backtests:
    conn = dd.connect_read_only(Path(path))
    try:
        return bv.load(conn, load_catalog(), as_of)
    finally:
        conn.close()


@st.cache_data(show_spinner=False, max_entries=2)
def backtest_workbook(path: str, modified: float, as_of: date | None) -> bytes:
    return bv.workbook(backtest_snapshot(path, modified, as_of), datetime.now(UTC))


@st.cache_data(show_spinner="Measuring execution quality...", max_entries=4)
def execution_snapshot(path: str, modified: float) -> tv.Execution | None:
    conn = dd.connect_read_only(Path(path))
    try:
        return tv.load(conn, load_catalog())
    finally:
        conn.close()


@st.cache_data(show_spinner=False, max_entries=64)
def order_day(path: str, modified: float, order_id: str) -> tv.OrderDay:
    conn = dd.connect_read_only(Path(path))
    try:
        return tv.order_day(conn, load_catalog(), execution_snapshot(path, modified),
                            order_id)
    finally:
        conn.close()


@st.cache_data(show_spinner=False, max_entries=2)
def execution_workbook(path: str, modified: float) -> bytes:
    return tv.workbook(execution_snapshot(path, modified), datetime.now(UTC))


@st.cache_data(show_spinner="Reading the risk run...", max_entries=4)
def risk_snapshot(path: str, modified: float) -> rv.Risk | None:
    conn = dd.connect_read_only(Path(path))
    try:
        return rv.load(conn)
    finally:
        conn.close()


@st.cache_data(show_spinner="Shocking the curves...", max_entries=2)
def stress_curves(path: str, modified: float) -> dict[tuple[str, str], pd.DataFrame]:
    conn = dd.connect_read_only(Path(path))
    try:
        return rv.shocked_curves(conn, load_catalog(), risk_snapshot(path, modified))
    finally:
        conn.close()


@st.cache_data(show_spinner=False, max_entries=2)
def risk_workbook(path: str, modified: float) -> bytes:
    return rv.workbook(risk_snapshot(path, modified), desk_snapshot(path, modified).run,
                       datetime.now(UTC))


@st.cache_data(show_spinner="Reading the margin run...", max_entries=4)
def margin_snapshot(path: str, modified: float) -> mv.Margin | None:
    conn = dd.connect_read_only(Path(path))
    try:
        return mv.load(conn)
    finally:
        conn.close()


@st.cache_data(show_spinner=False, max_entries=2)
def margin_workbook(path: str, modified: float) -> bytes:
    return mv.workbook(margin_snapshot(path, modified), desk_snapshot(path, modified).run,
                       datetime.now(UTC))


def card(row: pd.Series, labels: dict[str, str] | None = None) -> None:
    items = tables.card(row, labels)
    # Tall enough for every row: 35px a row plus the header.
    st.dataframe(items, width="stretch", hide_index=True, height=35 * (len(items) + 1) + 3)


def table(frame: pd.DataFrame, height: int | None = None, stale=None, **options) -> None:
    styler = tables.styled(frame, **options)
    if stale is not None:
        styler = tables.highlight(styler, stale)
    st.dataframe(styler, width="stretch", height=height or "auto", hide_index=True)


def pct(value: float) -> str | None:
    return None if pd.isna(value) else f"{value:+.1%}"


def pct_plain(value: float, digits: int = 1, signed: bool = False) -> str:
    if value is None or pd.isna(value):
        return "–"
    return f"{value:{'+' if signed else ''}.{digits}%}"


def bps(value: float) -> str:
    return "–" if pd.isna(value) else f"{value:+.1f} bps"


def usd_m(value: float) -> str:
    return f"${value / 1e6:,.1f}m".replace("$-", "−$")


def usd_short(value: float) -> str:
    """Millions from $1m, thousands below."""
    if abs(value) >= 1e6:
        return usd_m(value)
    return f"${value / 1e3:,.1f}k".replace("$-", "−$")


def first_run(path: Path) -> None:
    st.title("Commodities research platform")
    st.info("No market data is stored yet. Run `uv run cplat refresh` in the project folder, "
            "or download it here. It takes about ten seconds and needs no API keys.")
    if st.button("Download data", type="primary"):
        catalog = load_catalog()
        conn = db.connect(path)
        try:
            db.init(conn, catalog)
            with st.spinner("Downloading from EIA and Yahoo Finance..."):
                failed = [r for r in refresh(conn, catalog) if r.error]
                quality.run(conn, catalog, db.utcnow())
        finally:
            conn.close()
        for r in failed:
            st.error(f"{r.dataset} {r.entity}: {r.error}")
        if not failed:
            st.rerun()


def sidebar(latest: date) -> date | None:
    st.sidebar.header("Cutoff")
    earlier = st.sidebar.toggle("View as of an earlier date", key="point_in_time")
    as_of = None
    if earlier:
        as_of = st.sidebar.date_input(
            "As of", value=latest, min_value=date(2011, 1, 1), max_value=latest, key="as_of",
        )
    st.sidebar.caption(
        "Shows only what had been published by the cutoff, using each series' release lag, "
        "so every number is one a person could have seen that day. Values are the latest "
        "revision, not the first print."
    )
    st.sidebar.divider()
    st.sidebar.caption(
        "Market and fundamental data are real: US Energy Information Administration and "
        "Yahoo Finance. Backtests use the same data and follow the cutoff. So is Research, "
        "from SEC filings and Nasdaq's option quotes; it always uses the latest. The "
        "Trades, Execution, Risk and Breaks tabs are simulated: synthetic trades, priced "
        "from that real data. The cutoff does not apply to them."
    )
    return as_of


def markets(snap: dd.Snapshot, catalog) -> None:
    summary = snap.tables["Prices"]
    if summary.empty:
        st.info("No prices stored by this date.")
        return
    symbols = [i.symbol for i in catalog.instruments if i.symbol in summary.index]

    for col, sym in zip(st.columns(len(symbols)), symbols, strict=True):
        row = summary.loc[sym]
        col.metric(
            SHORT.get(sym, sym), f"{row.close:,.{3 if abs(row.close) < 10 else 2}f}",
            pct(row.ret_1d),
            help=f"{row['name']} ({sym}), {row.unit}. Close on {row.date}. Change is the "
                 "1-day return; blank on a roll session, where no like-for-like return exists.",
        )

    left, right = st.columns([3, 2])
    window = left.segmented_control("Window", list(dd.WINDOWS), default="1Y", key="window")
    chosen = right.multiselect("Instruments", symbols, default=symbols[:3], key="symbols")
    if not chosen or not window:
        st.caption("Choose a window and at least one instrument.")
        return
    returns = {s: snap.returns[s] for s in chosen if s in snap.returns}
    scale = charts.symbol_scale([i.symbol for i in catalog.instruments], list(returns))
    last = max(r.index[-1] for r in returns.values())
    start = dd.window_start(last, window)

    left, right = st.columns(2)
    with left:
        st.subheader("Growth of 100")
        st.altair_chart(charts.lines(dd.return_indices(returns, start), "Index", ",.1f",
                                     scale, axis_fmt=",.0f"), width="stretch")
        st.caption("Futures returns skip the session after each contract expiry, so a roll "
                   "is not shown as a price move. ETFs use the distribution-adjusted close.")
    with right:
        st.subheader("Realized volatility, 20 days")
        st.altair_chart(charts.lines(dd.rolling_vol(returns, start), "Annualized", ".0%",
                                     scale, zero=True), width="stretch")
        st.caption("Standard deviation of daily returns × √252, over the last 20 sessions.")

    left, right = st.columns(2)
    with left:
        st.subheader("Brent–WTI spot spread")
        spread = snap.tables["Brent-WTI spread"]
        spread = spread[spread.index >= start][["spread", "avg_1y"]].rename(
            columns={"spread": "Spread", "avg_1y": "1-year average"})
        st.altair_chart(charts.lines(spread, "USD/bbl", ",.2f", charts.SPREAD_SCALE,
                                     axis_fmt=",.0f"),
                        width="stretch")
        st.caption("EIA spot prices, which compare the same delivery timing. Front-month "
                   "futures often refer to different months, so they are not used; the "
                   "futures curves below compare the same delivery month.")
    with right:
        st.subheader("Return correlation, last year")
        st.altair_chart(charts.correlation(snap.tables["Correlation 1y"]), width="stretch")
        st.caption("Daily returns over the last 252 sessions, each pair on dates both traded.")

    st.subheader("Summary")
    table(summary.drop(columns=["name"]), scale_by_row=True)
    curves_section(snap)


def curves_section(snap: dd.Snapshot) -> None:
    st.subheader("Futures curves")
    c = snap.curves
    if c is None:
        st.info(f"{snap.curves_error}. The curves need single contract months, which "
                "`cplat refresh` stores.")
        return
    shape = cvv.structures(c)
    places = curves_report.decimals(c)
    symbols = list(c.markets)
    for col, sym in zip(st.columns(len(symbols)), symbols, strict=True):
        s = shape[sym]
        fmt = f",.{places[sym]}f"
        col.metric(
            f"{SHORT.get(sym, sym)}, a year out", s["state"],
            f"carry {s['carry_12m']:+.1%} a year", delta_color="off", delta_arrow="off",
            help=f"Front {s['m1']:{fmt}}, the same month a year later (M13) "
                 f"{s['m13']:{fmt}}, 12-month strip {s['strip_12m']:{fmt}}. Front end "
                 f"(M2 vs front, {s['m2_vs_m1']:+.1%}): {s['front_state'].lower()}. Carry: "
                 "what a long position rolled monthly earns in a year if the curve keeps "
                 f"its shape. Settlements on {s['date']}.")
    sym = st.segmented_control("Future", symbols, default=symbols[0],
                               format_func=lambda s: SHORT.get(s, s), key="curve") or symbols[0]
    m = c.markets[sym]
    left, right = st.columns(2)
    with left:
        st.markdown(f"**{SHORT.get(sym, sym)} curve, {m.inst.unit}**")
        lines = cvv.curve_lines(c, sym)
        scale = charts.with_benchmark(list(lines.columns), "A year ago")
        st.altair_chart(charts.forward_curve(lines, m.inst.unit, f",.{places[sym]}f", scale),
                        width="stretch")
        st.caption("Each contract month's settlement. A month and a year ago show the same "
                   "delivery months, so the gap between the lines is how the price for that "
                   "month has moved. A month not trading then, or not stored, has no point.")
    with right:
        st.markdown("**Front end: later months against the front**")
        years = st.segmented_control("History", list(cvv.HISTORY), default="All",
                                     key="curve_history") or "All"
        front = cvv.front_end(c, sym, cvv.HISTORY[years])
        st.altair_chart(charts.lines_with_gaps(front, "Premium over the front", "+.0%",
                                               charts.named_scale(list(front.columns))),
                        width="stretch")
        st.caption("Above zero: contango, later months dearer. Below: backwardation. M13 "
                   "is the same calendar month a year on, so gas's winter premium cancels. "
                   f"Contract 2 from {cvv.sources(c, sym)}. No free source the "
                   "platform may use covers it from April 2024 until the stored contracts "
                   "reach it, so that stretch is blank.")
    flagged = snap.findings[(snap.findings.check_name == "front_contract")
                            & (snap.findings.entity == sym)]
    if len(flagged):
        st.warning(f"`cplat check` found {len(flagged)} session(s), latest "
                   f"{flagged.period.max()}, where the source's continuous {SHORT.get(sym)} "
                   "price was not the front contract's settlement: it had moved to another "
                   "contract early. The curve uses each contract's own settlement; returns "
                   "across that switch elsewhere on the platform include a roll.")
    left, right = st.columns([2, 3])
    with left:
        st.markdown(f"**Calendar spreads, front minus later month, {m.inst.unit}**")
        table(cvv.spreads(c, sym), labels=curves_report.LABELS)
        winter = (" H–J: March minus April of the coming spring, two fixed contracts: "
                  "how tight storage is expected at the end of winter." if sym == "NG" else "")
        st.caption("Each on its own session's curve, so the contracts change at each roll. "
                   f"Positive in backwardation.{winter}")
    with right:
        st.markdown("**Brent − WTI by delivery month**")
        table(cvv.brent_wti(c))
        st.caption("The same delivery month on both curves, unlike the front months above: "
                   "the first six both hold and the last. Brent's contract for a month "
                   "stops trading a month before WTI's. All months are in `cplat curves`.")


def distillate_section(snap: dd.Snapshot) -> None:
    st.subheader("Weekly distillate balance, kbbl/d")
    dist = snap.tables["Distillate balance"]
    if dist.empty:
        st.info("Not enough weekly data by this date.")
        return
    recent = dist.tail(BALANCE_WEEKS)
    recent.index = recent.index.strftime("%Y-%m-%d")
    table(recent.T.rename_axis("Week ending"), rows_are_fields=True)
    st.caption("Diesel and heating oil. Product supplied is EIA's implied demand: output + "
               "imports − exports − the stock change. So the residual is rounding only; "
               f"`cplat check` fails if it passes ±{quality.RECONCILE_LIMIT:g} kbbl/d in any "
               f"of the last {quality.RECONCILE_WEEKS} weeks. Stocks in kbbl.")
    left, right = st.columns(2)
    with left:
        st.markdown("**Days of supply against the five-year range**")
        cover = snap.tables["Distillate cover vs 5y"]
        cover = cover[cover.index > cover.index[-1] - pd.DateOffset(years=3)]
        st.altair_chart(charts.seasonal(cover, "Days", "Days of supply"), width="stretch")
        st.caption("Stocks over four-week average product supplied: how long stocks would "
                   "last at recent demand. Low cover tends to come with a wide crack.")
    with right:
        st.markdown("**Diesel crack: NY Harbor ULSD − WTI, spot**")
        crack = snap.tables["Diesel crack"]
        crack = crack[crack.index > crack.index[-1] - pd.DateOffset(years=3)]
        crack = crack[["spread", "avg_1y"]].rename(
            columns={"spread": "Spread", "avg_1y": "1-year average"})
        st.altair_chart(charts.lines(crack, "USD/bbl", ",.2f", charts.SPREAD_SCALE,
                                     axis_fmt=",.0f"), width="stretch")
        st.caption("ULSD spot × 42 gallons minus WTI spot, both from EIA: the refiner's "
                   "margin on a barrel turned into diesel.")


def forecast_section(snap: dd.Snapshot) -> None:
    st.subheader("Gas storage forecast")
    fc = snap.forecast
    if fc is None:
        st.info(f"{snap.forecast_error}. The forecast needs EIA storage and NOAA degree "
                "days.")
        return
    acc = fs.accuracy(fc.history).set_index(["method", "season"])
    model_mae = acc.loc[("Model", "All weeks"), "mae"]
    naive_mae = acc.loc[("Five-year average", "All weeks"), "mae"]
    n = fc.next_week
    cols = st.columns(4)
    if n is None:
        cols[0].metric("Next report", "No weather yet",
                       help="No degree days are published yet for the week after the last "
                            "report.")
    else:
        cols[0].metric(f"Next report, week to {n['week']:%d %b}",
                       f"{n['forecast']:+.0f} bcf",
                       f"{n['forecast_miss']:+.0f} vs five-year average", delta_color="off",
                       delta_arrow="off",
                       help=f"Due {n['report_day']:%a %d %b} (EIA's usual Thursday). "
                            f"{n['weather_days']} of 7 days of weather published; any "
                            "missing day counts at its normal.")
        cols[1].metric("Five-year average", f"{n['avg_5y_change']:+.0f} bcf",
                       help="The average change for this week over the previous five "
                            "years: the market's first guess.")
        cols[2].metric("Weather effect", f"{n['weather_effect']:+.0f} bcf",
                       help=f"Heating degree days {n['hdd']:.0f} against a normal of "
                            f"{n['hdd_normal']:.0f}; cooling {n['cdd']:.0f} against "
                            f"{n['cdd_normal']:.0f}. Trend effect "
                            f"{n['trend_effect']:+.0f} bcf.")
    cols[3].metric("Typical miss", f"{model_mae:.0f} bcf",
                   f"five-year average {naive_mae:.0f}", delta_color="off", delta_arrow="off",
                   help=f"Mean absolute error over {len(fc.history)} weeks from "
                        f"{fc.history.index[0]:%b %Y}, each forecast made the Wednesday "
                        "before its report.")
    left, right = st.columns([3, 2])
    with left:
        lines = dd.forecast_lines(fc)
        st.altair_chart(charts.lines(lines, "Weekly change, bcf", "+,.0f",
                                     charts.with_benchmark(list(lines.columns),
                                                           "Five-year average"), zero=True),
                        width="stretch")
        st.caption("Each forecast made the Wednesday before the report, from that week's "
                   "heating and cooling degree days against normal and last week's miss, "
                   "fitted on the five years before it. Real data: EIA and NOAA.")
    with right:
        st.markdown("**Mean absolute error, bcf**")
        table(dd.forecast_accuracy(fc), labels={
            **forecast_report.LABELS, "all_weeks": "All weeks",
            "withdrawal": "Nov-Mar", "injection": "Apr-Oct"})
        st.caption(f"Over {len(fc.history)} weeks from {fc.history.index[0]:%b %Y}. "
                   "The model calls the side of the five-year average the report lands "
                   f"on {fs.direction(fc.history):.0%} of the time. Weather explains most "
                   "of a winter week's miss, and little of a summer one's. Supply shocks "
                   "the weather cannot show, such as frozen wells in February 2021 and "
                   "December 2022, give the largest misses.")
    st.markdown("**Latest weeks**")
    table(dd.forecast_recent(fc), labels=forecast_report.LABELS)


def fundamentals(snap: dd.Snapshot, catalog) -> None:
    if not snap.seasonal:
        st.info("No fundamentals published by this date.")
        return
    meta = {s.series_id: s for s in catalog.series}
    weekly = snap.tables["Weekly snapshot"]
    shown = [sid for sid in HEADLINE if sid in weekly.index]
    for col, sid in zip(st.columns(len(shown)), shown, strict=True):
        row = weekly.loc[sid]
        vs = "" if pd.isna(row.vs_avg_pct) else f"{row.vs_avg_pct:+.1%} vs 5y avg"
        col.metric(row["name"], f"{row.value:,.0f} {row.unit}", vs or None, delta_color="off",
                   help=f"Week ending {row.period}. Change on the week {row.change:+,.1f}.")

    options = list(snap.seasonal)
    sid = st.selectbox(
        "Series", options, index=0, key="series",
        format_func=lambda s: f"{meta[s].name} ({meta[s].frequency})",
    )
    frame, unit = snap.seasonal[sid]
    years = st.segmented_control("Years shown", [2, 3, 5], default=3, key="years") or 3
    recent = frame[frame.index > frame.index[-1] - pd.DateOffset(years=years)]
    st.altair_chart(charts.seasonal(recent, unit, meta[sid].name), width="stretch")
    st.caption("Shaded: the lowest to highest value on the same calendar date in each of "
               "the previous five years. Weekly dates are interpolated between reports. "
               "The current year never enters its own range.")

    st.subheader("Against the five-year average")
    columns = ["name", "period", "unit", "value", "change", "vs_year_ago", "avg_5y", "vs_avg",
               "vs_avg_pct", "min_5y", "max_5y"]
    st.markdown("**Weekly**")
    table(weekly[columns], scale_by_row=True)
    st.markdown("**Monthly** (gas flows in bcf/d, crude flows in kbbl/d)")
    table(snap.tables["Monthly snapshot"][columns], scale_by_row=True)

    st.subheader("Weekly crude balance, kbbl/d")
    crude = snap.tables["Crude balance"]
    if crude.empty:
        st.info("Not enough weekly data by this date.")
    else:
        recent = crude.tail(BALANCE_WEEKS)
        recent.index = recent.index.strftime("%Y-%m-%d")
        table(recent.T.rename_axis("Week ending"), rows_are_fields=True)
        st.caption("Unaccounted = actual change in commercial + SPR stocks − (production + "
                   "transfers + imports − exports − refinery input). EIA publishes the same "
                   "residual. The chart shows the difference between the two.")
        diff = crude.difference_vs_eia.iloc[-104:]
        st.altair_chart(charts.bars_with_limits(diff, "Computed − published, kbbl/d",
                                                quality.RECONCILE_LIMIT), width="stretch")
        st.caption(f"`cplat check` fails if any of the last {quality.RECONCILE_WEEKS} weeks "
                   f"is outside ±{quality.RECONCILE_LIMIT:g} kbbl/d (dashed). Rounding in "
                   "EIA's tables leaves up to about 2.")

    distillate_section(snap)
    forecast_section(snap)

    st.subheader("Monthly gas balance, bcf/d")
    gas = snap.tables["Gas balance"]
    if gas.empty:
        st.info("Not enough monthly data by this date.")
    else:
        recent = gas.tail(BALANCE_MONTHS)
        recent.index = recent.index.strftime("%Y-%m")
        table(recent.T.rename_axis("Month"), rows_are_fields=True)
        changes = gas[["actual_storage_change", "implied_storage_change"]].iloc[-36:]
        changes = changes.rename(columns={"implied_storage_change": "Implied by flows",
                                          "actual_storage_change": "Actual"})
        st.altair_chart(charts.lines(changes, "Storage change, bcf/d", ",.1f",
                                     charts.named_scale(list(changes.columns)), zero=True),
                        width="stretch")
        st.caption("The residual holds EIA's balancing item, supplemental fuels and base gas "
                   f"changes. It is not reconciled to a published figure "
                   f"(mean {gas.residual.mean():+.2f} bcf/d over the stored history).")


BENCHMARK_NAME = {"CL": "WTI", "NG": "Henry Hub"}


def research(r: rs.Research | None, path: Path) -> None:
    st.caption("Real data throughout: financials from the companies' SEC filings, share "
               "and benchmark prices from the market. The model and its checks are "
               "described in the README.")
    if r is None:
        st.info("No companies in the catalog.")
        return
    if r.error:
        st.info(f"{r.error}. The model needs SEC filings and share prices: run "
                "`uv run cplat refresh`.")
        return
    text = rs.note()
    if text:
        with st.expander("Research note", expanded=True, icon=":material/description:"):
            st.markdown(text)

    st.subheader("Against the market")
    table(rs.summary(r), labels=equity_report.LABELS)
    st.caption("Forecast: one year at today's front-month price with production at the "
               "latest year's. Implied: the benchmark price at which the company's median "
               "EV/EBITDA over its last five year ends gives today's enterprise value. "
               "Equity % per 1%: the model's if the move were permanent; the market's from "
               "a year of daily returns.")

    tickers = [v.company.ticker for v in r.valuations]
    names = {v.company.ticker: f"{v.company.name} ({v.company.ticker})" for v in r.valuations}
    ticker = st.segmented_control("Company", tickers, default=tickers[0], required=True,
                                  format_func=names.get, key="research_company")
    v = r.get(ticker)
    m, d = v.market, v.drivers
    bench = BENCHMARK_NAME.get(v.company.benchmark, v.company.benchmark)
    gas = v.company.benchmark == "NG"
    price_fmt = "$,.3f" if gas else "$,.2f"
    cols = st.columns(5)
    cols[0].metric("Share price", f"${m['share_price']:,.2f}",
                   help=f"Close on {m['share_date']}. Market cap "
                        f"${m['market_cap'] / 1e9:,.1f}bn, enterprise value "
                        f"${m['ev'] / 1e9:,.1f}bn.")
    cols[1].metric("P/E", f"{m['pe']:.1f}", help=f"On model EPS of ${m['eps']:.2f} at "
                   f"{bench} {m['benchmark_price']:{price_fmt[1:]}}.")
    cols[2].metric("FCF yield", f"{m['fcf_yield']:.1%}",
                   help="Model free cash flow to shareholders over market cap.")
    cols[3].metric(f"{bench} implied", f"${m['implied_benchmark']:{price_fmt[1:]}}",
                   f"{m['implied_vs_today']:+.0%} vs today", delta_color="off",
                   delta_arrow="off",
                   help=f"At its median EV/EBITDA of {m['median_ev_ebitda']:.1f} over the "
                        f"last five year ends. Today {m['benchmark_price']:{price_fmt[1:]}}.")
    cols[4].metric("FCF breakeven", f"${m['fcf_breakeven']:{price_fmt[1:]}}",
                   help=f"The {bench} price at which free cash flow to shareholders is "
                        f"zero. It covers last year's dividend from "
                        f"${m['dividend_breakeven']:{price_fmt[1:]}}.")

    left, right = st.columns(2)
    with left:
        st.subheader(f"Earnings and cash flow across {bench} prices")
        st.altair_chart(charts.price_curve(rs.curve(v), rs.markers(v), f"{bench} price",
                                           "USD per share", x_fmt=price_fmt),
                        width="stretch")
        st.caption("One year at each price, everything else held. The lines are straight "
                   "because the model is: sales and EBITDA move linearly with the price.")
    with right:
        st.subheader("Model against reported EBITDA")
        lines = rs.backtest_lines(v)
        if lines.empty:
            st.caption("Not enough years to test.")
        else:
            st.altair_chart(charts.lines(lines, "USD billions", ",.2f", charts.named_scale(
                list(lines.columns)), zero=True), width="stretch")
            how = ("lines fitted to the earlier years" if d.method == "fitted"
                   else "the previous year's drivers")
            st.caption(f"Each year predicted from {how} at that year's actual price, against "
                       "simply repeating last year's EBITDA.")

    left, right = st.columns([2, 3])
    with left:
        st.markdown("**Drivers**")
        row, labels = rs.driver_card(v)
        card(row, labels={**equity_report.LABELS, **labels})
    with right:
        if len(v.products):
            st.markdown(f"**By product, {d.year}**")
            table(v.products.reset_index().drop(columns=["company_units"]).rename(
                columns={"benchmark_price": "benchmark_price_avg"}),
                labels=equity_report.LABELS)
            st.caption("Realized price over the benchmark's average that year. Volumes from "
                       "the reserves note, sales from the revenue note of the 10-K.")
        if d.method == "fitted":
            st.markdown("**The fit**")
            st.caption(f"EBITDA = ${d.ebitda_fixed / 1e9:,.2f}bn + "
                       f"${d.ebitda_slope / 1e9:,.2f}bn per $1 of {bench}, over "
                       f"{v.company.fit_from}-{d.year}, R² {d.fit_r2:.2f}. The company does "
                       "not tag its volumes, so the line is fitted to annual results. A good "
                       "fit does not make the benchmark the cause: compare the market's "
                       f"sensitivity, {m['beta']:.2f}% per 1%, with the model's "
                       f"{m['model_elasticity']:.2f}%.")
        st.markdown("**EV/EBITDA at past year ends**")
        # "price" here is a share price; the trading tabs give that name four decimals.
        table(v.multiples.rename(columns={"price": "share_price"}), labels=equity_report.LABELS,
              stale=(~v.multiples.used.astype(bool)).to_numpy())
        st.caption("Shaded: left out of the median, because price x shares disagrees with "
                   "the public float the company reported.")
    options_section(r, ticker, path)

    checks = rs.checks(r, ticker)
    with st.expander(f"Data checks: {len(checks)} corrections or exclusions"):
        table(checks, labels=equity_report.LABELS)
    st.download_button(
        "Download the model workbook", research_workbook(str(path), path.stat().st_mtime),
        file_name=f"model_{m['share_date']}.xlsx", icon=":material/download:",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def options_section(r: rs.Research, ticker: str, path: Path) -> None:
    st.subheader("Options around earnings")
    if r.options_error or ticker not in r.options:
        st.info(f"{r.options_error or 'No option quotes for ' + ticker}. Option quotes are "
                "snapshotted by `uv run cplat refresh`.")
        return
    o = r.options[ticker]
    row, e = o.row(), o.event
    up = o.upcoming
    st.caption(f"Real quotes as of {o.surface.day}, share price ${o.surface.spot:,.2f}. "
               "The source keeps no history, so a snapshot is stored each trading day. "
               "Volatilities are computed here from the bids and asks; the method is in the "
               "README and the workbook's notes.")
    cols = st.columns(5)
    cols[0].metric("Next earnings (est.)", f"{up['reaction_day']:%d %b %Y}" if up else "–",
                   help=(f"The release a year earlier ({up['based_on']}) plus 52 weeks; "
                         f"released {up['timing']}." if up else "No release a year back."))
    cols[1].metric("Implied earnings move", pct_plain(row["expected_move"]),
                   help=f"Expected size of the earnings-day move, from the "
                        f"{e['pre_expiry']} and {e['post_expiry']} expiries. At the bid "
                        f"and ask: {pct_plain(row['expected_move_low'])} to "
                        f"{pct_plain(row['expected_move_high'])}.")
    cols[2].metric("Average past move", pct_plain(row["mean_past_move"]),
                   help=f"Average size of the move on the last {row['past_events']} "
                        "earnings days.")
    cols[3].metric("ATM vol, before → after", f"{pct_plain(row['pre_atm'], 0)} → "
                   f"{pct_plain(row['post_atm'], 0)}",
                   help="At-the-money implied volatility of the expiries either side of "
                        "the next earnings.")
    cols[4].metric("25Δ risk reversal", pct_plain(row["post_rr25"], signed=True),
                   help="25-delta call vol less 25-delta put vol, on the expiry after "
                        "earnings. Negative: downside protection costs more than upside.")
    if e["note"]:
        st.caption(f"Earnings move: {e['note']}.")

    left, right = st.columns(2)
    with left:
        st.markdown("**At-the-money volatility by expiry**")
        st.altair_chart(charts.term_structure(
            rs.term_points(o), up["reaction_day"] if up else None, "Next earnings (est.)"),
            width="stretch")
        st.caption("Bars run from the vol at the bid to the vol at the ask. Expiries "
                   "quoted too wide to read are left out (see Data checks).")
    with right:
        st.markdown("**Smile either side of earnings**")
        points = rs.smile_points(o)
        if points.empty:
            st.caption("No expiry on one side of the next earnings.")
        else:
            st.altair_chart(charts.smile(points), width="stretch")
            st.caption("Out-of-the-money puts left of 100%, calls right. Line: the fitted "
                       "smile.")
    left, right = st.columns(2)
    with left:
        st.markdown("**The shares on past earnings days**")
        moves = rs.past_moves(o)
        if moves.empty:
            st.caption("No past releases with share prices around them.")
        else:
            st.altair_chart(charts.earnings_moves(moves, row["expected_move"]),
                            width="stretch")
            st.caption("Close to close on the first session after each 8-K with results. "
                       "Dashed: the size of move the options imply for the next.")
    with right:
        st.markdown("**Typical move around earnings**")
        if o.study.empty:
            st.caption("No past releases with share prices around them.")
        else:
            st.altair_chart(charts.event_study(o.study, float(o.moves.normal_move.median())),
                            width="stretch")
            st.caption(f"Median size of each session's move over "
                       f"{int(o.study.events.max())} releases, against the median ordinary "
                       "day before each.")
    with st.expander(f"Term structure and skew: {len(o.term)} expiries"):
        table(o.term, labels=options_report.LABELS)
    if len(o.history) > 1:
        st.markdown("**Snapshots so far**")
        table(o.history, labels=options_report.LABELS)
    checks = rs.option_checks(r, ticker)
    with st.expander(f"Options data checks: {len(checks)} expiries left out or flagged"):
        table(checks, labels=options_report.LABELS)
    st.download_button(
        "Download the options workbook", options_workbook(str(path), path.stat().st_mtime),
        file_name=f"options_{o.surface.day}.xlsx", icon=":material/download:",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def backtests(b: bv.Backtests, catalog, path: Path, as_of: date | None) -> None:
    st.caption("Real data: EIA's weekly stocks and the futures' prices, each report used "
               "only from the first close after it was published. Follows the cutoff in "
               "the sidebar. The rules and checks are described in the README.")
    if b.error:
        st.info(f"{b.error}. The backtests need stored fundamentals and futures prices: "
                "run `uv run cplat refresh`.")
        return
    h = bv.headline(b)
    cols = st.columns(4)
    cols[0].metric("Window", f"{h['years']:.1f} years",
                   help=f"{h['start']} to {h['end']}: from the first session at which all "
                        f"{h['strategies']} strategies hold a position.")
    cols[1].metric("Strategies with evidence of an edge",
                   f"{h['evidence']} of {h['strategies']}",
                   help=f"A t-statistic of {bv.T_EVIDENCE:g} or more: over this window, a "
                        f"Sharpe ratio of {h['evidence_sharpe']:.2f}.")
    cols[2].metric("Best Sharpe ratio", f"{h['best_sharpe']:+.2f}",
                   f"long only {h['best_long_only']:+.2f}", delta_color="off",
                   delta_arrow="off",
                   help=f"{h['best']}, t-statistic {h['best_t']:+.2f}. Long only: holding "
                        "the same future, sized and costed the same way.")
    cols[3].metric("All nine together", f"{h['all_sharpe']:+.2f} Sharpe",
                   f"{h['all_return']:+.1%} a year", delta_color="off", delta_arrow="off",
                   help=f"Equal weights. Maximum drawdown {h['all_drawdown']:.1%}.")

    symbols = [i.symbol for i in catalog.instruments]
    left, right = st.columns([2, 3])
    with left:
        st.subheader("Sharpe ratio by strategy")
        bars = bv.sharpe_bars(b)
        scale = charts.symbol_scale(symbols, list(dict.fromkeys(bars.market)))
        st.altair_chart(charts.sharpe_bars(bars, scale, h["evidence_sharpe"]),
                        width="stretch")
        st.caption(f"Net of costs, each sized to 10% volatility. Dashed: the Sharpe ratio "
                   f"that would be a t-statistic of ±{bv.T_EVIDENCE:g} over the window. "
                   "Nine were tested, so one near the line could still be chance.")
    with right:
        markets = list(dict.fromkeys(bars.market))
        names = {i.symbol: i.name.split(",")[0] for i in catalog.instruments}
        symbol = st.segmented_control("Future", markets, default=markets[0], required=True,
                                      format_func=lambda s: f"{s}: {names.get(s, s)}",
                                      key="backtest_market")
        st.subheader("Growth of 1, net of costs")
        wide = bv.growth(b, symbol)
        line_scale = charts.with_benchmark(list(wide.columns), bv.LONG_ONLY)
        st.altair_chart(charts.lines(wide, "Growth of 1", ",.2f", line_scale),
                        width="stretch")
        st.caption("Long only: always long the same future, sized and costed the same "
                   "way. A signal adds something only if it beats that, or does as well "
                   "without being the same bet.")

    st.subheader("One strategy")
    strategy = st.selectbox("Strategy", bars.strategy.tolist(), key="backtest_strategy")
    left, right = st.columns([2, 3])
    with left:
        card(bv.strategy_card(b, strategy), labels=backtest_report.LABELS)
    with right:
        st.markdown("**Position held, × capital**")
        st.altair_chart(charts.lines(bv.position(b, strategy), "× capital", "+.2f",
                                     charts.named_scale(["Position"]), zero=True),
                        width="stretch")
        st.caption("Long above zero, short below. Sized at each decision to 10% "
                   "volatility, at most 3x.")
        st.markdown("**Latest decisions**")
        table(bv.recent_decisions(b, strategy),
              labels={**backtest_report.LABELS, "reading_value": "Reading"})

    st.subheader("Every strategy")
    table(b.sheets["Summary"].drop(columns=["start", "end", "years"]),
          labels=backtest_report.LABELS)
    left, right = st.columns(2)
    with left:
        st.markdown("**Robustness: Sharpe ratio**")
        table(b.sheets["Robustness"], labels=backtest_report.LABELS)
        st.caption("A result from timing errors or luck tends not to survive acting a week "
                   "late or splitting the window.")
    with right:
        st.markdown("**Latest signals**")
        table(b.sheets["Latest signals"], labels=backtest_report.LABELS)
    st.markdown("**Return by calendar year**")
    table(bv.by_year(b).reset_index(), labels=backtest_report.LABELS)
    st.download_button(
        "Download the backtest workbook",
        backtest_workbook(str(path), path.stat().st_mtime, as_of),
        file_name=f"backtest_{b.bt.end.date()}.xlsx", icon=":material/download:",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def trades(desk: dk.Desk | None, catalog) -> None:
    st.warning(SIMULATED, icon=":material/science:")
    if desk is None:
        st.info("No simulated trades yet. Run `uv run cplat simulate`.")
        return
    run = desk.run
    st.caption(f"Run {run['run_id']}, seed {run['seed']}: trade dates {run['first_date']} "
               f"to {run['last_date']}. Clock {run['clock_utc'].replace('T', ' ')[:16]} UTC, "
               "the end of the latest stored price bar; nothing later is recorded.")
    h = dk.headline(desk)
    cols = st.columns(5)
    cols[0].metric("Orders", f"{h['orders']:,}",
                   help=f"Including {h['rejected']} rejected at entry by a hard pre-trade "
                        "check, which were never sent.")
    cols[1].metric("Fill rate", f"{h['fill_rate']:.1%}",
                   help="Quantity filled over quantity ordered, for orders that were sent. "
                        "Limit orders the market did not reach are cancelled at the close.")
    cols[2].metric("Traded value", f"${h['notional'] / 1e6:,.0f}m",
                   help="Gross notional of all allocations, in US dollars.")
    cols[3].metric("Awaiting confirmation", h["awaiting_confirmation"],
                   help="Allocations the broker has not confirmed by the clock.")
    cols[4].metric("Failed settlements open", h["failed_open"],
                   help="ETF trades whose delivery failed and have not yet settled.")

    symbols = [i.symbol for i in catalog.instruments]
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Traded value by week")
        weekly = dk.weekly_notional(desk.trades, symbols)
        st.altair_chart(charts.stacked_bars(
            weekly / 1e6, "USD millions", ",.1f", charts.symbol_scale(symbols, list(weekly)),
            axis_fmt=",.0f"), width="stretch")
        st.caption("Gross notional of allocations, by trade date. Futures notional is "
                   "price × contract size × contracts.")
    with right:
        st.subheader("Lifecycle")
        table(dk.lifecycle_table(desk.status))
        st.caption("Orders: NEW → PARTIALLY_FILLED → FILLED or CANCELLED, or REJECTED at "
                   "entry by a hard pre-trade check. Allocations: "
                   "ALLOCATED → CONFIRMED → SETTLED (ETFs, delivery versus payment), via "
                   "FAILED if late, or CLEARED (futures).")

    st.subheader("Blotter")
    left, mid, right = st.columns(3)
    all_status = sorted(desk.trades.status.unique())
    accounts = sorted(desk.trades.account_id.unique())
    picked = left.multiselect("Instruments", symbols, default=symbols, key="desk_symbols")
    status = mid.multiselect("Status", all_status, default=all_status, key="desk_status")
    acct = right.multiselect("Accounts", accounts, default=accounts, key="desk_accounts")
    shown = dk.filter_trades(desk.trades, picked, status, acct)
    columns = ["trade_date", "alloc_id", "account_id", "symbol", "contract", "side",
               "quantity", "price", "notional", "broker", "status", "settle_date",
               "broker_ref"]
    st.caption(f"{len(shown):,} of {len(desk.trades):,} allocations, latest first. Each is "
               "one account's share of an order, at the order's average fill price.")
    table(shown[columns], height=380)

    st.subheader("Trade lookup")
    order_ids = desk.orders.sort_values("order_id", ascending=False).order_id.tolist()
    order_id = st.selectbox("Order", order_ids, key="desk_order")
    if order_id:
        order = desk.orders.set_index("order_id", drop=False).loc[order_id]
        left, right = st.columns([2, 3])
        with left:
            card(order[["order_id", "trade_date", "symbol", "contract", "side", "order_type",
                        "quantity", "limit_price", "arrival_utc", "arrival_price", "filled",
                        "avg_price", "fills", "broker", "trader", "status"]])
        with right:
            st.markdown("**Audit trail**")
            table(dk.trail(desk, order_id))
            st.caption("Every state change, in time order. The ledger rejects illegal moves "
                       "and any event dated before the previous one.")

    st.subheader("Orders by instrument")
    table(dk.by_instrument(desk.orders))


def execution(x: tv.Execution | None, path: Path, catalog) -> None:
    st.warning("**Simulated.** Orders and fills are synthetic, made by `cplat simulate`. "
               "Every benchmark (arrival, VWAP, ranges, closes, volumes) is real market "
               "data.", icon=":material/science:")
    if x is None:
        st.info("No simulated trades yet. Run `uv run cplat simulate`.")
        return
    h = tv.headline(x)
    st.caption(f"Trade dates {x.run['first_date']} to {x.run['last_date']}: {h['orders']:,} "
               "finished orders, filled or cancelled at the close. Costs are in basis points "
               "of each benchmark: positive is a cost, negative a saving. Averages are "
               "weighted by filled notional.")
    cols = st.columns(6)
    cols[0].metric("Filled notional", f"${h['notional'] / 1e6:,.0f}m",
                   help=f"{h['filled_orders']:,} of {h['orders']:,} finished orders filled "
                        "at least in part.")
    cols[1].metric("vs arrival", bps(h["arrival_bps"]),
                   help="Average fill price against the open of the hourly bar the order "
                        "arrived in: the price when the decision was made.")
    cols[2].metric("vs interval VWAP", bps(h["interval_vwap_bps"]),
                   help="Against the volume-weighted price of the hours the order worked "
                        "in, which takes out the market's own move.")
    cols[3].metric("Shortfall", bps(h["shortfall_bps"]),
                   help="Cost against arrival on the filled part, plus the move from arrival "
                        "to the close on what was not filled, over the order's value at "
                        "arrival. The price of not finishing.")
    cols[4].metric("Beat interval VWAP", f"{h['beat_vwap']:.0%}",
                   help="Share of filled orders whose average price was better than the "
                        "interval VWAP.")
    cols[5].metric("Outliers", h["outliers"],
                   help=f"Orders whose cost against interval VWAP is more than "
                        f"{tca.OUTLIER_Z:g} robust standard deviations from "
                        "the instrument's median, or that took over "
                        f"{tca.HIGH_PARTICIPATION:.0%} of the market's volume.")

    st.subheader("Costs by group")
    grouping = st.segmented_control("Group by", list(tv.GROUPINGS), default="Order type",
                                    required=True, key="tca_group")
    summary, key = tv.grouped(x, grouping)
    left, right = st.columns([3, 2])
    with left:
        st.altair_chart(charts.grouped_bars(
            tv.costs_long(summary, key), summary[key].astype(str).tolist(),
            charts.named_scale(list(tv.BENCHMARKS.values())), "bps, positive is a cost"),
            width="stretch")
    with right:
        st.caption("**vs arrival** is what the trading cost from the decision price. **vs "
                   "interval VWAP** compares it with the market over the same hours. "
                   "**Shortfall** also charges unfilled quantity with the move from arrival "
                   "to the close, which is how a limit order's missed fills show up.")
        st.caption("Fills are simulated evenly through each bar's range, with no market "
                   "impact and no broker or trader skill, so differences between brokers or "
                   "traders here are noise.")
    table(summary, labels=exec_report.LABELS)

    symbols = [i.symbol for i in catalog.instruments]
    left, right = st.columns(2)
    with left:
        st.subheader("Cost against order size")
        points = tv.scatter(x)
        st.altair_chart(charts.cost_scatter(points, charts.symbol_scale(
            symbols, [s for s in symbols if s in set(points.symbol)])), width="stretch")
        st.caption("Each filled order. Order size against the 20-day average daily volume "
                   "before the trade date, log scale. Ringed: outliers.")
    with right:
        st.subheader("Volume by hour")
        profile = x.sheets["Volume by hour"].set_index("hour")
        st.altair_chart(charts.profile(profile, charts.symbol_scale(
            symbols, list(profile.columns))), width="stretch")
        st.caption("Share of each instrument's day-session volume by hour, over the days the "
                   "desk traded. Futures in Chicago time, ETFs in New York time.")

    st.subheader("Liquidity")
    table(x.sheets["Liquidity"], labels=exec_report.LABELS)
    st.caption("ADV: average daily volume over the 20 sessions before the last trade date. "
               "Hourly range: median high-low range of a day-session hour. Participation: "
               "quantity filled over the market's volume in the hours worked.")

    st.subheader("Outliers")
    flagged = tv.outliers(x)
    if flagged.empty:
        st.caption("None.")
    else:
        table(flagged, labels=exec_report.LABELS)

    st.subheader("Orders")
    costs = x.sheets["Orders"]
    left, right = st.columns(2)
    picked = left.multiselect("Instruments", symbols, default=symbols, key="tca_symbols")
    types = sorted(costs.order_type.unique())
    kinds = right.multiselect("Order type", types, default=types, key="tca_types")
    shown = tv.filter_orders(costs, picked, kinds)
    columns = ["order_id", "trade_date", "symbol", "side", "order_type", "quantity",
               "filled", "fill_rate", "arrival_price", "avg_price", "interval_vwap",
               "arrival_bps", "interval_vwap_bps", "shortfall_bps", "range_position",
               "participation", "pct_adv"]
    table(shown[columns].reset_index(drop=True), height=320, labels=exec_report.LABELS,
          stale=shown.order_id.isin(flagged.order_id).to_numpy())
    st.caption(f"{len(shown):,} of {len(costs):,} orders, latest first. Shaded: outliers.")

    st.subheader("Order detail")
    ordered = (flagged.order_id.drop_duplicates().tolist()
               + [o for o in shown.order_id if o not in set(flagged.order_id)])
    names = {o: f"{o} · outlier" if o in set(flagged.order_id) else o for o in ordered}
    order_id = st.selectbox("Order", ordered, key="tca_order", format_func=names.get)
    if order_id:
        row = costs.set_index("order_id", drop=False).loc[order_id]
        left, right = st.columns([2, 3])
        with left:
            card(row[["order_id", "trade_date", "symbol", "side", "order_type", "broker",
                      "quantity", "filled", "arrival_price", "avg_price", "interval_vwap",
                      "day_vwap", "close", "arrival_bps", "interval_vwap_bps",
                      "day_vwap_bps", "close_bps", "shortfall_bps", "range_position",
                      "minutes", "participation", "pct_adv"]], labels=exec_report.LABELS)
        with right:
            day = order_day(str(path), path.stat().st_mtime, order_id)
            st.altair_chart(charts.order_day(day), width="stretch")
            st.caption("The day's hourly bars, high to low, in exchange local time. Black "
                       "dots: the fills. Shaded: from arrival to the last fill; the interval "
                       "VWAP covers the whole hours in it.")
            table(day.fills.drop(columns="at"))
    st.download_button(
        "Download the execution workbook", execution_workbook(str(path), path.stat().st_mtime),
        file_name=f"execution_{x.run['last_date']}.xlsx", icon=":material/download:",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def risk(r: rv.Risk | None, desk: dk.Desk | None, path: Path, catalog) -> None:
    st.warning("**Simulated.** Positions come from the simulated trades, made by `cplat "
               "simulate`. Marks, returns and volumes are real market data. A few orders are "
               "entered wrong on purpose, to exercise the pre-trade checks.",
               icon=":material/science:")
    if desk is None:
        st.info("No simulated trades yet. Run `uv run cplat simulate`, then "
                "`uv run cplat risk`.")
        return
    if r is None:
        st.info("No risk run yet. Run `uv run cplat risk`.")
        return
    h = rv.headline(r)
    limits = r.limits
    st.caption(f"Risk run {r.run.risk_run_id}, {r.run.created_at.replace('T', ' ')[:16]} "
               f"UTC. Positions marked at each day's close; the last is {h['date']}. Limits "
               "are the ones the run was checked against.")
    d = rv.daily(r)
    recent = d.tail(60)
    cols = st.columns(6)
    cols[0].metric("Gross exposure", usd_m(h["gross"]), f"{h['gross_use']:.0%} of limit",
                   delta_color="off", delta_arrow="off",
                   help=f"Sum of absolute market values. Limit ${limits.gross / 1e6:,.0f}m.")
    cols[1].metric("Net exposure", usd_m(h["net"]),
                   help="Long market value minus short.")
    cols[2].metric("VaR 99%, 1 day", usd_m(h["var"]), f"{h['var_use']:.0%} of limit",
                   delta_color="off", delta_arrow="off", chart_data=recent.var_99.tolist(),
                   help=f"Historical simulation over {risk_var.WINDOW} days of real "
                        f"returns. Limit ${limits.var_99 / 1e6:,.2f}m. Trend: last 60 "
                        "closes.")
    cols[3].metric("Cumulative P&L", usd_m(h["cum_pnl"]),
                   chart_data=recent.cum_pnl.tolist(),
                   help=f"Mark-to-market since the first trade date. Drawdown from the peak "
                        f"{usd_m(h['drawdown'])}. Trend: last 60 closes.")
    cols[4].metric("Limit breaches", h["breaches"],
                   help=f"End-of-day checks beyond a limit, on {h['breach_days']} days. "
                        "Warnings start at "
                        f"{limits.warn_at:.0%} of a limit.")
    cols[5].metric("Rejected orders", h["rejected"],
                   help="Orders a hard pre-trade check stopped before they were sent.")

    left, right = st.columns(2)
    with left:
        st.subheader("VaR against its limit")
        st.altair_chart(charts.lines_with_limit(
            rv.var_lines(r), "USD", "$,.0f", charts.named_scale(["VaR 99%", "ES 97.5%"]),
            limits.var_99, limits.warn_at * limits.var_99), width="stretch")
        st.caption(f"1-day VaR at 99% and expected shortfall at 97.5%. Dashed: the limit "
                   f"(red) and the warning level, {limits.warn_at:.0%} of it (grey). The two "
                   "measures track closely: for normal returns, ES at 97.5% is about VaR at "
                   "99%, which is why regulators chose that level when they moved to ES.")
    with right:
        st.subheader("Cumulative P&L and drawdown")
        st.altair_chart(charts.lines(rv.pnl_lines(r), "USD", "$,.0f", charts.named_scale(
            ["Cumulative P&L", "Drawdown"]), zero=True, axis_fmt="$,.2s"), width="stretch")
        st.caption("Drawdown: distance below the highest cumulative P&L so far, counted "
                   "from zero.")

    st.subheader("VaR backtest")
    test = r.sheets["VaR backtest"].iloc[0]
    st.altair_chart(charts.backtest(rv.backtest(r)), width="stretch")
    st.caption(f"Each day's P&L on positions held overnight against the VaR at the previous "
               f"close. Losses went beyond VaR on {test.exceptions:.0f} of {test.days:.0f} "
               f"days, against {test.expected:.1f} expected at 99%; Kupiec's test gives "
               f"p = {test.kupiec_p:.2f} (below 0.05 would reject the model).")

    stress_section(r, path, catalog)

    exposure = rv.exposure(r)
    symbols = [i.symbol for i in catalog.instruments]
    exposure = exposure.set_index("symbol").reindex(
        [s for s in symbols if s in set(exposure.symbol)]).reset_index()
    st.subheader(f"Exposure at the close of {h['date']}")
    left, right = st.columns([3, 2])
    with left:
        st.altair_chart(charts.exposure_bars(exposure, charts.symbol_scale(
            symbols, exposure.symbol.tolist())), width="stretch")
    with right:
        st.caption("Net market value per instrument: long to the right, short to the left. "
                   "Instruments with no position are left out.")
    table(exposure, labels=risk_report.LABELS)
    st.caption("Net quantity in contracts or shares; its limit applies to the desk's net "
               "position in each instrument.")

    st.subheader("Alert log")
    alerts = r.stored["alerts"]
    table(r.sheets["Alerts by check"], labels=risk_report.LABELS)
    left, mid, right = st.columns(3)
    stages = sorted(alerts.stage.unique())
    checks = sorted(alerts.check_name.unique())
    actions = sorted(alerts.action.unique())
    pick_stage = left.multiselect("Stage", stages, default=stages, key="risk_stages")
    pick_check = mid.multiselect("Check", checks, default=checks, key="risk_checks")
    pick_action = right.multiselect("Action", actions, default=actions, key="risk_actions")
    log = rv.alert_log(alerts, pick_stage, pick_check, pick_action)
    columns = ["at_utc", "stage", "check_name", "entity", "value", "limit_value",
               "utilization", "action", "detail"]
    table(log[columns], height=380, labels=risk_report.LABELS,
          stale=log.action.isin(rv.FLAGGED).to_numpy())
    st.caption(f"{len(log):,} of {len(alerts):,} alerts, latest first. Shaded: breaches and "
               "rejections. Pre-trade checks replay each order in arrival order, using only "
               "fills before it; end-of-day checks run after the US close.")

    st.subheader("Rejected at entry")
    rejected = r.sheets["Rejected orders"]
    if rejected.empty:
        st.caption("None.")
    else:
        shown = rv.alert_log(rejected, stages, checks, actions)
        table(shown[["at_utc", "entity", "check_name", "value", "limit_value", "detail"]],
              labels=risk_report.LABELS)
        st.caption("Each was entered wrong on purpose by the simulation. The Trades tab's "
                   "trade lookup shows its audit trail.")

    st.subheader("Positions")
    days = sorted(r.stored["positions"].date.unique(), reverse=True)
    day = st.selectbox("At the close of", days, key="risk_day")
    table(rv.positions_on(r, day), height=320, labels=risk_report.LABELS)
    st.caption("Per account and position: a futures contract or an ETF. Futures are held to "
               "their last trading day and closed at its close.")
    with st.expander("Limits"):
        table(rv.limits_shown(r), labels=risk_report.LABELS)
    st.download_button(
        "Download the risk workbook", risk_workbook(str(path), path.stat().st_mtime),
        file_name=f"risk_{h['date']}.xlsx", icon=":material/download:",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def stress_section(r: rv.Risk, path: Path, catalog) -> None:
    limits = r.limits
    table_ = r.sheets["Stress tests"]
    st.subheader("Stress tests")
    if table_.empty:
        st.caption("No positions to stress.")
        return
    day = table_.date.iloc[0]
    worst = table_.iloc[0]
    st.caption(f"Today's positions under real past shocks and made-up curve moves "
               f"(config/stress.toml). At the close of {day} the worst is "
               f"**{worst.scenario}**: {usd_m(worst.pnl_worst)}, "
               f"{worst.var_multiple:.1f} times that day's VaR.")
    st.altair_chart(charts.lines_with_limit(
        rv.stress_lines(r), "USD", "$,.0f",
        charts.named_scale(["VaR 99%", "Worst historical replay", "Worst curve shock"]),
        limits.daily_loss, limits.warn_at * limits.daily_loss), width="stretch")
    st.caption(f"Each close's 1-day VaR beside the largest loss in any historical replay "
               f"and in any curve shock. Dashed: the daily loss limit "
               f"(${limits.daily_loss / 1e6:,.2f}m, red) and its warning level. A replay "
               "runs over days or weeks, so it is checked against the daily limit as the "
               "loss the desk could take before it could act.")
    shown = table_[["scenario", "pnl_worst", "worst_on", "futures_worst", "var_multiple",
                    "daily_loss_use", "gross_use", "action"]]
    table(shown, labels={**risk_report.LABELS, "pnl_worst": "P&L, worst point",
                         "worst_on": "Worst point on", "futures_worst": "Variation margin",
                         "daily_loss_use": "Vs daily loss limit",
                         "gross_use": "Gross vs limit"},
          stale=shown.action.eq("BREACH").to_numpy())
    st.caption("In USD. P&L at the replay's worst point (a curve shock has only one), and "
               "the futures part of it: variation margin, paid by the desk the next "
               "morning where negative. Shaded: beyond the daily loss limit or, after the "
               "move, the gross exposure limit. The workbook also has each replay's P&L at "
               "its end.")

    scenarios = rv.scenarios(r)
    names = [s.name for s in scenarios.all]
    pick = st.selectbox("Scenario", names, key="stress_scenario")
    chosen = next(s for s in scenarios.all if s.name == pick)
    st.caption(" ".join(x for x in (stress.describe(chosen).capitalize() + ".", chosen.note)
                        if x))
    symbols = [i.symbol for i in catalog.instruments]
    left, right = st.columns(2)
    with left:
        by = rv.stress_by_symbol(r, pick)
        by = by.set_index("symbol").reindex([s for s in symbols if s in set(by.symbol)]) \
            .reset_index()
        st.altair_chart(charts.pnl_bars(by, charts.symbol_scale(symbols, by.symbol.tolist()),
                                        "P&L, USD"), width="stretch")
        st.caption("P&L per instrument at the scenario's worst point for the desk.")
    with right:
        if chosen.kind == "historical":
            path_ = rv.stress_path(r, pick)
            st.altair_chart(charts.lines(path_.to_frame("Desk P&L"), "USD", "$,.0f",
                                         charts.named_scale(["Desk P&L"]), zero=True,
                                         axis_fmt="$,.2s", date_fmt="%d %b %Y"),
                            width="stretch")
            st.caption(f"The desk's P&L through the replay, on the positions at the close "
                       f"of {day}.")
        else:
            curves = stress_curves(str(path), path.stat().st_mtime)
            futures = [sym for (name, sym) in curves if name == pick]
            if futures:
                sym = st.segmented_control("Future", futures, default=futures[0],
                                           key="stress_future") or futures[0]
                wide = curves[(pick, sym)].rename(columns={"now": "Latest",
                                                           "shocked": "Shocked"})
                st.altair_chart(charts.forward_curve(
                    wide, sym, "$,.2f" if sym in ("CL", "BZ") else "$,.3f",
                    charts.named_scale(["Latest", "Shocked"])), width="stretch")
                st.caption("The latest stored curve before and after the shock.")
    moves = rv.stress_moves(r, pick)
    with st.expander("What the scenario does to each instrument"):
        table(moves, labels=risk_report.LABELS)
        st.caption("Replays: the front month's (or ETF's) cumulative move, in dollars where "
                   "measured in price, as a fraction where in return; and the sessions with "
                   "no like-for-like move, which count as none. Curve shocks: the move by "
                   "place on the curve.")


def margin_section(m: mv.Margin | None, path: Path) -> None:
    st.header("Margin at the clearing broker")
    if m is None:
        st.info("No margin run yet. Run `uv run cplat margin`.")
        return
    h = mv.headline(m)
    st.caption(f"Statement dates {m.run.first_date} to {m.run.last_date}, clearing broker "
               f"{m.run.clearer}. The statements are simulated, with errors injected on "
               "purpose; settlement prices are real. Initial margin rates are this "
               "project's estimates, not the exchange's.")
    cols = st.columns(5)
    cols[0].metric("Initial margin", usd_short(h["initial_margin"]),
                   help=f"Desk total at the close of {h['date']}: open contracts times the "
                        f"rate per contract. Peak {usd_m(h['peak'])}.")
    cols[1].metric("Variation margin", usd_short(h["variation_margin"]),
                   help="The day's mark-to-market on the desk's futures, settled in cash. "
                        "Positive is paid to the desk.")
    cols[2].metric("Desk's call", usd_short(h["call"]),
                   f"clearing broker {usd_short(h['fcm_call'])}", delta_color="off",
                   delta_arrow="off",
                   help="Change in initial margin less variation margin, paid the next "
                        "morning. Positive: the desk pays. The clearing broker's call is "
                        "worked out from its own statement. Totals across the accounts.")
    cols[3].metric("Disputed calls", h["disputed"],
                   help=f"Account-days, of {h['account_days']:,}, on which the two calls "
                        f"differ by more than ${margin_report.DISPUTE:.2f}.")
    cols[4].metric("Open margin breaks", h["open_breaks"],
                   help=f"{h['breaks']} raised in all. The reconciliation found "
                        f"{h['found']} of the {h['expected']} breaks the injected errors "
                        "must cause, on the right days.")

    left, right = st.columns(2)
    with left:
        st.subheader("Initial margin by account")
        st.altair_chart(charts.lines(mv.initial_margin_lines(m), "USD", "$,.0f",
                                     charts.named_scale(mv.accounts(m)), zero=True,
                                     axis_fmt="$,.2s"), width="stretch")
        st.caption("Collateral held by the clearing broker while positions are open. It "
                   "follows the open contracts, which fall to nothing when a contract "
                   "expires, and steps when the monthly review changes the rate per "
                   "contract.")
    with right:
        st.subheader(f"Last statement, {h['date']}")
        # Renamed so the shared tables show it in dollars, not to a price's decimals.
        summary = m.sheets["Summary"][["account_id", "initial_margin", "call", "fcm_call",
                                       "difference"]].rename(columns={"difference": "gap"})
        table(summary, labels={**margin_report.LABELS, "initial_margin": "Initial margin",
                               "call": "Desk's call", "fcm_call": "Broker's call",
                               "gap": "Difference"},
              stale=(summary.gap.abs() > margin_report.DISPUTE).to_numpy())
        st.caption("In USD. Difference: the clearing broker's call less the desk's. Shaded "
                   "where they disagree. A wrong line "
                   "is often made up in the next day's call, as the change in initial "
                   "margin is measured from the previous statement.")

    st.subheader("Margin breaks")
    table(m.sheets["Breaks by category"].drop(columns=["source", "kind"]),
          labels=margin_report.LABELS)
    open_ = m.sheets["Open breaks"]
    if len(open_):
        table(open_[["break_id", "category", "alloc_id", "desk_value", "cpty_value",
                     "difference", "opened_on", "age_days"]],
              labels=margin_report.LABELS)
    st.caption("A statement line is identified by its date, account and contract. Position "
               "and settlement price must match exactly, cash to the cent. Each statement "
               "date is reconciled with the statements received by 06:00 UTC the next day.")
    disputed = m.sheets["Disputed calls"]
    with st.expander(f"Disputed calls ({len(disputed)})"):
        table(disputed[["date", "account_id", "call", "fcm_call", "difference"]], height=320,
              labels=margin_report.LABELS)
    with st.expander("Initial margin rates"):
        table(m.sheets["Margin rates"], labels=margin_report.LABELS)
        st.caption(f"Per contract: the {margin_rates.LEVEL:.0%} largest absolute "
                   f"two-session move over the last {margin_rates.WINDOW} sessions, at the "
                   f"price before the review, rounded up to ${margin_rates.ROUND_TO:,.0f}. "
                   "Reviewed on the first session of each month. Real exchange rates also "
                   "credit offsetting positions, which this leaves out.")
    st.download_button(
        "Download the margin workbook", margin_workbook(str(path), path.stat().st_mtime),
        file_name=f"margin_{m.run.last_date}.xlsx", icon=":material/download:",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def breaks(desk: dk.Desk | None, path: Path) -> None:
    st.warning(SIMULATED + " Errors were injected into the counterparty files on purpose.",
               icon=":material/science:")
    if desk is None:
        st.info("No simulated trades yet. Run `uv run cplat simulate`, then "
                "`uv run cplat reconcile`.")
        return
    if desk.recon is None:
        st.info("Not reconciled yet. Run `uv run cplat reconcile`.")
        return
    run = desk.recon["run"].iloc[0]
    st.caption(f"Recon days {run.first_date} to {run.last_date} ({run.days} days). Each uses "
               "the broker and custodian files as received by 06:00 UTC the next morning.")
    h = dk.break_headline(desk)
    cols = st.columns(5)
    cols[0].metric("Open breaks", h["open_breaks"],
                   help="Disagreements with a broker or the custodian, unresolved on the last "
                        "recon day.")
    cols[1].metric(f"Open over {recon_report.STALE_AFTER} days", h["stale"])
    cols[2].metric("Clean first time, broker", f"{h['clean_broker']:.1%}",
                   help="Share of trades with no break on the first day they were "
                        "reconciled against the broker's confirmations.")
    cols[3].metric("Clean first time, custodian", f"{h['clean_custodian']:.1%}",
                   help="The same, for ETF trades against the custodian's settlement report.")
    cols[4].metric("Open exceptions", h["open_exceptions"],
                   help="Problems both sides agree on: a failed settlement, or a trade still "
                        "pending after its settlement date.")

    left, right = st.columns(2)
    with left:
        st.subheader("Open items by day")
        over_time = dk.open_over_time(desk.recon["daily"])
        st.altair_chart(charts.lines(over_time, "Open", ",.0f",
                                     charts.named_scale(list(over_time.columns)), zero=True),
                        width="stretch")
        st.caption("Breaks and exceptions open at each recon day's cutoff.")
    with right:
        st.subheader("Breaks raised by category")
        counts = dk.category_counts(desk.recon["breaks"])
        st.altair_chart(charts.category_bars(counts, charts.named_scale(
            list(dk.SOURCES.values()))), width="stretch")
        st.caption("Missing records include confirmations that arrived after the cutoff, "
                   "which resolve the next day.")

    st.subheader("Open items")
    sources = st.multiselect("Source", list(dk.SOURCES), default=list(dk.SOURCES),
                             format_func=dk.SOURCES.get, key="break_sources")
    items = dk.open_items(desk, sources)
    stale_after = recon_report.STALE_AFTER
    columns = ["break_id", "counterparty", "category", "alloc_id", "ext_ref", "trade_date",
               "desk_value", "cpty_value", "opened_on", "age_days"]
    table(items[columns], height=320, stale=items.age_days > stale_after)
    st.caption(f"Oldest first. Shaded: open more than {stale_after} recon days. Age counts "
               "recon days since the break opened.")

    st.subheader("Break detail")
    all_breaks = desk.recon["breaks"].set_index("break_id")
    names = {b: f"{b} · {dk.label(r.category)} · "
                f"{r.alloc_id if isinstance(r.alloc_id, str) else r.ext_ref} · "
                f"{r.status.lower()}" for b, r in all_breaks.iterrows()}
    # Open items first, oldest first, then the rest.
    choices = items.break_id.tolist() + sorted(set(all_breaks.index) - set(items.break_id))
    break_id = st.selectbox("Break", choices, key="break_id", format_func=names.get)
    if break_id:
        row = all_breaks.loc[break_id]
        left, right = st.columns([2, 3])
        with left:
            card(pd.concat([pd.Series({"break_id": break_id}),
                            row.drop(["last_seen_on"])]))
        with right:
            records = dk.records_for(desk, row)
            st.markdown(f"**{dk.SOURCES[row.source]} records** behind it, every version")
            if records.empty:
                st.caption("None received.")
            else:
                table(records)
            if isinstance(row.alloc_id, str):
                st.markdown("**The trade's audit trail**")
                table(dk.trail(desk, dk.order_of(row.alloc_id)))

    st.subheader("By counterparty")
    table(desk.sheets["By counterparty"])
    st.caption("Missing: trades the counterparty had not reported by the cutoff. Field and "
               "record errors: everything else, including duplicates and unknown trades.")
    st.subheader("Open items by age")
    table(desk.sheets["Aging (open)"])
    with st.expander("By category, monthly, and time to resolve"):
        table(desk.sheets["By category"])
        table(desk.sheets["Monthly"])
        table(desk.sheets["Time to resolve"])

    score = desk.recon["score"]
    totals = score[["expected", "found", "missed", "unexplained"]].sum()
    st.subheader("Engine check")
    st.caption(f"Simulation only. Of {totals.expected} breaks the injected errors and "
               f"lifecycle events must cause, the engine found {totals.found} exactly (same "
               f"category, trade, open day and resolve day), missed {totals.missed}, and "
               f"raised {totals.unexplained} without cause.")
    with st.expander("By category"):
        table(score)
    st.download_button(
        "Download the reconciliation workbook", recon_workbook(str(path), path.stat().st_mtime),
        file_name=f"recon_{run.last_date}.xlsx", icon=":material/download:",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def data_quality(snap: dd.Snapshot) -> None:
    st.caption("Findings are reported and logged; stored data is never altered. "
               "**error**: the data is wrong or missing and downstream numbers cannot be "
               "trusted. **warning**: unusual but possibly real, so a person should look.")
    findings, fresh = snap.findings, snap.freshness
    failed = int((fresh.last_attempt == "failed").sum())
    errors = int((findings.severity == "error").sum())
    cols = st.columns(4)
    ran = (snap.check_ran_at or "never").replace("T", " ").rstrip("Z")
    cols[0].metric("Last check", ran[:10],
                   help=f"{ran} UTC. Run `cplat check` to refresh the findings.")
    cols[1].metric("Errors", errors)
    cols[2].metric("Warnings", len(findings) - errors)
    cols[3].metric("Failed fetches", failed, help="Datasets whose latest download failed.")
    if snap.as_of:
        st.caption("This tab always shows the latest state of the store, not the cutoff.")

    st.subheader("Findings from the last check")
    if snap.check_ran_at is None:
        st.info("No check has run yet. Run `uv run cplat check`.")
    else:
        table(dd.findings_summary(findings))
        with st.expander(f"All {len(findings)} findings"):
            checks = sorted(findings.check_name.unique())
            pick = st.multiselect("Checks", checks, default=checks, key="checks")
            table(findings[findings.check_name.isin(pick)].reset_index(drop=True),
                  height=400)

    st.subheader("Freshness")
    table(fresh, height=400)

    st.subheader("Revisions")
    if snap.revisions.empty:
        st.caption("No source has changed a stored number yet.")
    else:
        st.caption("When a source changes a number already stored, the old value is logged "
                   "here before it is overwritten. Most recent first.")
        table(snap.revisions, height=300)


def main() -> None:
    st.set_page_config(page_title="Commodities research platform", layout="wide")
    path = db_path()
    if not dd.has_data(path):
        first_run(path)
        return
    catalog = load_catalog()
    conn = dd.connect_read_only(path)
    try:
        latest = dd.latest_date(conn)
    finally:
        conn.close()
    as_of = sidebar(latest)
    snap = snapshot(str(path), path.stat().st_mtime, as_of)

    st.title("Commodities research platform")
    st.caption("US crude, natural gas and distillate. Data "
               f"{'as of ' + str(as_of) if as_of else 'latest'}; newest stored date {latest}.")
    modified = path.stat().st_mtime
    desk = desk_snapshot(str(path), modified)
    (tab_markets, tab_fundamentals, tab_research, tab_backtests, tab_trades, tab_execution,
     tab_risk, tab_breaks, tab_quality) = st.tabs(
        ["Markets", "Fundamentals", "Research", "Backtests", "Trades", "Execution", "Risk",
         "Breaks", "Data quality"])
    with tab_markets:
        markets(snap, catalog)
    with tab_fundamentals:
        fundamentals(snap, catalog)
    with tab_research:
        research(research_snapshot(str(path), modified), path)
    with tab_backtests:
        backtests(backtest_snapshot(str(path), modified, as_of), catalog, path, as_of)
    with tab_trades:
        trades(desk, catalog)
    with tab_execution:
        execution(execution_snapshot(str(path), modified), path, catalog)
    with tab_risk:
        risk(risk_snapshot(str(path), modified), desk, path, catalog)
        if desk is not None:
            margin_section(margin_snapshot(str(path), modified), path)
    with tab_breaks:
        breaks(desk, path)
    with tab_quality:
        data_quality(snap)


main()
