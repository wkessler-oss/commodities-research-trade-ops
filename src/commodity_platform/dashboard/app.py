"""Streamlit dashboard: markets, fundamentals, the simulated desk, its reconciliation, and
data quality. Run with `cplat dashboard`.

It reads the same SQLite store as the command line and never changes stored data, except
for the first-run download offered when the store is empty. The Trades and Breaks tabs
show simulated trades and are labeled as such.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from commodity_platform import db, quality
from commodity_platform.config import db_path, load_catalog
from commodity_platform.dashboard import charts, tables
from commodity_platform.dashboard import data as dd
from commodity_platform.dashboard import desk as dk
from commodity_platform.ingestion.runner import refresh
from commodity_platform.recon import report as recon_report

# Short labels for the price tiles; the full name is in each tile's help.
SHORT = {"CL": "WTI", "BZ": "Brent", "NG": "Henry Hub gas", "USO": "Crude ETF (USO)",
         "UNG": "Gas ETF (UNG)", "XLE": "Energy equities (XLE)"}
HEADLINE = ["WCESTUS1", "W_EPC0_SAX_YCUOK_MBBL", "NW2_EPG0_SWO_R48_BCF", "WCRFPUS2"]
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


def card(row: pd.Series) -> None:
    items = tables.card(row)
    # Tall enough for every row: 35px a row plus the header.
    st.dataframe(items, width="stretch", hide_index=True, height=35 * (len(items) + 1) + 3)


def table(frame: pd.DataFrame, height: int | None = None, stale=None, **options) -> None:
    styler = tables.styled(frame, **options)
    if stale is not None:
        styler = tables.highlight(styler, stale)
    st.dataframe(styler, width="stretch", height=height or "auto", hide_index=True)


def pct(value: float) -> str | None:
    return None if pd.isna(value) else f"{value:+.1%}"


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
        "Yahoo Finance. The Trades and Breaks tabs are simulated: synthetic trades, priced "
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
                   "futures often refer to different months, so they are not used.")
    with right:
        st.subheader("Return correlation, last year")
        st.altair_chart(charts.correlation(snap.tables["Correlation 1y"]), width="stretch")
        st.caption("Daily returns over the last 252 sessions, each pair on dates both traded.")

    st.subheader("Summary")
    table(summary.drop(columns=["name"]), scale_by_row=True)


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
    st.caption(f"US crude and natural gas. Data {'as of ' + str(as_of) if as_of else 'latest'}"
               f"; newest stored date {latest}.")
    desk = desk_snapshot(str(path), path.stat().st_mtime)
    tab_markets, tab_fundamentals, tab_trades, tab_breaks, tab_quality = st.tabs(
        ["Markets", "Fundamentals", "Trades", "Breaks", "Data quality"])
    with tab_markets:
        markets(snap, catalog)
    with tab_fundamentals:
        fundamentals(snap, catalog)
    with tab_trades:
        trades(desk, catalog)
    with tab_breaks:
        breaks(desk, path)
    with tab_quality:
        data_quality(snap)


main()
