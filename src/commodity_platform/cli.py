"""Command line for the platform. `cplat --help` lists the commands."""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from . import db, quality, reports
from .backtest import report as backtest_report
from .backtest import run as backtest_run
from .config import ROOT, db_path, load_catalog
from .curves import curve as curves_curve
from .curves import report as curves_report
from .equity import model as equity_model
from .equity import options as equity_options
from .equity import options_report
from .equity import report as equity_report
from .execution import report as exec_report
from .forecast import report as forecast_report
from .forecast import storage as forecast_storage
from .ingestion.runner import refresh
from .margin import report as margin_report
from .margin import run as margin_run
from .recon import check as recon_check
from .recon import report as recon_report
from .recon import run as recon_run
from .risk import report as risk_report
from .risk import run as risk_run
from .risk.limits import load as load_limits
from .trading import blotter, simulate
from .weekly import page as weekly_page
from .weekly import sections as weekly


def cmd_refresh(conn, catalog, args) -> int:
    failed, missed = 0, 0
    for r in refresh(conn, catalog):
        if r.error and r.best_effort:
            missed += 1
            print(f"WARN   {r.dataset:13} {r.entity:22} {r.error}", file=sys.stderr)
        elif r.error:
            failed += 1
            print(f"FAILED {r.dataset:13} {r.entity:22} {r.error}", file=sys.stderr)
        else:
            print(f"ok     {r.dataset:13} {r.entity:22} fetched {r.fetched:6} "
                  f"new {r.inserted:6} revised {r.revised:5}")
    print(f"\n{failed} job(s) failed" if failed else "\nall required jobs succeeded")
    if missed:
        print(f"{missed} best-effort job(s) failed (option quotes from an unofficial source); "
              "they do not fail the refresh, and the stored data is kept")
    return 1 if failed else 0


def cmd_check(conn, catalog, args) -> int:
    findings = quality.run(conn, catalog, db.utcnow())
    if findings:
        print(quality.summarize(findings).to_string(index=False))
    errors = sum(f.severity == "error" for f in findings)
    print(f"\n{errors} error(s), {len(findings) - errors} warning(s)")
    return 1 if errors else 0


def cmd_status(conn, catalog, args) -> int:
    for title, sql in (
        ("Daily bars", "SELECT symbol, count(*) n, min(trade_date) first, max(trade_date) last "
                       "FROM daily_bars GROUP BY symbol"),
        ("Hourly bars", "SELECT symbol, count(*) n, min(start_utc) first, max(start_utc) last "
                        "FROM hourly_bars GROUP BY symbol"),
        ("Fundamentals", "SELECT series_id, name, frequency, count(*) n, max(period_end) last "
                         "FROM observations JOIN series USING (series_id) GROUP BY series_id "
                         "ORDER BY commodity, frequency"),
        ("Degree days", "SELECT series, count(*) n, min(day) first, max(day) last "
                        "FROM degree_days GROUP BY series"),
        ("Futures contract months", "SELECT root, count(DISTINCT contract) months, "
                                    "min(delivery) first_month, max(delivery) last_month, "
                                    "count(*) n, max(trade_date) last "
                                    "FROM futures_bars GROUP BY root"),
        ("Revisions", "SELECT dataset, entity, count(*) n, max(detected_at) last "
                      "FROM revisions GROUP BY dataset, entity"),
    ):
        frame = pd.read_sql(sql, conn)
        print(f"\n{title}\n{frame.to_string(index=False) if len(frame) else '(none)'}")
    return 0


def _print(title: str, frame: pd.DataFrame, transpose: bool = False) -> None:
    body = reports.for_terminal(frame, transpose=transpose) if len(frame) else "(no data)"
    print(f"\n{title}\n{body}")


def _as_of_label(args) -> str:
    return f"as of {args.as_of}" if args.as_of else "latest"


def cmd_fundamentals(conn, catalog, args) -> int:
    t = reports.tables(conn, catalog, args.as_of)
    columns = ["name", "period", "unit", "value", "change", "vs_year_ago", "avg_5y", "vs_avg",
               "vs_avg_pct"]
    print(f"Fundamentals, {_as_of_label(args)}")
    _print("Weekly, against the five-year average", t["Weekly snapshot"][columns])
    _print("Monthly (gas flows in bcf/d), against the five-year average",
           t["Monthly snapshot"][columns])
    _print("Crude balance, kbbl/d (last 6 weeks)", t["Crude balance"].tail(6), transpose=True)
    _print("Gas balance, bcf/d (last 6 months)", t["Gas balance"].tail(6), transpose=True)
    _print("Distillate balance, kbbl/d; stocks kbbl (last 6 weeks)",
           t["Distillate balance"].tail(6), transpose=True)
    return 0


def cmd_prices(conn, catalog, args) -> int:
    t = reports.tables(conn, catalog, args.as_of)
    summary = t["Prices"].drop(columns=["name", "unit"])
    print(f"Prices, {_as_of_label(args)}")
    _print("Returns exclude roll sessions; volatility annualized", summary, transpose=True)
    _print("Return correlation, last year", t["Correlation 1y"])
    _print("Brent-WTI spot spread, USD/bbl (last 5 days)", t["Brent-WTI spread"].tail(5))
    _print("Diesel crack, NY Harbor ULSD - WTI spot, USD/bbl (last 5 days)",
           t["Diesel crack"].tail(5))
    return 0


def cmd_export(conn, catalog, args) -> int:
    label = (args.as_of or date.today()).isoformat()
    path = args.out or ROOT / "data" / f"research_{label}.xlsx"
    reports.to_excel(reports.tables(conn, catalog, args.as_of), path, args.as_of, db.utcnow())
    print(f"wrote {path}")
    return 0


SIMULATED = "SIMULATED TRADES: synthetic orders and operations, real market prices."


def cmd_simulate(conn, catalog, args) -> int:
    params = simulate.Params(seed=args.seed) if args.seed is not None else simulate.Params()
    counts = simulate.simulate(conn, catalog, params)
    info = blotter.run_info(conn)
    print(SIMULATED)
    print(f"run {info['run_id']}, seed {info['seed']}: {info['first_date']} to "
          f"{info['last_date']}, clock {info['clock_utc']}")
    print(", ".join(f"{v} {k}" for k, v in counts.items() if k != "run_id"))
    return 0


def cmd_blotter(conn, catalog, args) -> int:
    info = blotter.run_info(conn)
    if info is None:
        print("No simulated trades yet. Run `cplat simulate`.")
        return 1
    print(SIMULATED)
    print(f"run {info['run_id']}, seed {info['seed']}, {info['first_date']} to "
          f"{info['last_date']}, clock {info['clock_utc']}")
    _print("Lifecycle status", blotter.status_summary(conn))
    orders = blotter.orders(conn)
    _print("Orders by instrument", blotter.by_instrument(orders).set_index("symbol"))
    columns = ["trade_date", "settle_date", "account_id", "symbol", "contract", "side",
               "quantity", "price", "notional", "status"]
    trades = blotter.trades(conn).set_index("alloc_id")
    _print("Latest trades (allocations)", trades[columns].tail(12))
    return 0


def cmd_reconcile(conn, catalog, args) -> int:
    """Reconcile every day of the simulated desk, print the results, write the workbook."""
    if blotter.run_info(conn) is None:
        print("No simulated trades yet. Run `cplat simulate`.")
        return 1
    result = recon_run.reconcile_all(conn)
    stored = recon_run.stored(conn)
    score = recon_check.score(conn, result.days, result.breaks)
    sheets = recon_report.tables(stored, score)
    run = stored["run"].iloc[0]
    print(SIMULATED)
    print(f"Reconciled {run.first_date} to {run.last_date} ({run.days} recon days), "
          "files as received by 06:00 UTC the next day")
    for title, name in (("Summary", "Summary"), ("Breaks and exceptions by category",
                                                 "By category"),
                        ("By counterparty", "By counterparty"),
                        ("Open items by age", "Aging (open)")):
        frame = sheets[name]
        print(f"\n{title}\n{recon_report.for_terminal(frame) if len(frame) else '(none)'}")
    columns = ["break_id", "counterparty", "category", "alloc_id", "desk_value", "cpty_value",
               "opened_on", "age_days"]
    oldest = sheets["Open items"][columns].head(10)
    print(f"\nOldest open items\n{recon_report.for_terminal(oldest) if len(oldest) else '(none)'}")
    totals = score[["expected", "found", "missed", "unexplained"]].sum()
    print(f"\nEngine check (simulation only): {totals.found} of {totals.expected} expected "
          f"breaks found exactly, {totals.missed} missed, {totals.unexplained} without cause")
    path = args.out or ROOT / "data" / f"recon_{run.last_date}.xlsx"
    recon_report.to_excel(sheets, recon_report.notes(stored, db.utcnow()), path)
    print(f"wrote {path}")
    return 0


def cmd_execution(conn, catalog, args) -> int:
    """Execution quality of the simulated orders against real market data."""
    info = blotter.run_info(conn)
    if info is None:
        print("No simulated trades yet. Run `cplat simulate`.")
        return 1
    sheets = exec_report.tables(conn, catalog)
    print(SIMULATED)
    print(f"Execution quality, trade dates {info['first_date']} to {info['last_date']}. "
          "Costs in basis points; positive is a cost.")
    cost_columns = ["orders", "fill_rate", "arrival_bps", "interval_vwap_bps",
                    "shortfall_bps", "beat_vwap", "range_position", "participation"]
    for title, name, key in (("All orders", "Summary", "group"),
                             ("By order type", "By order type", "order_type"),
                             ("By instrument", "By instrument", "symbol"),
                             ("By broker", "By broker", "broker")):
        print(f"\n{title}\n{exec_report.for_terminal(sheets[name][[key, *cost_columns]])}")
    print(f"\nLiquidity\n{exec_report.for_terminal(sheets['Liquidity'])}")
    flagged = sheets["Outliers"]
    print(f"\nOutliers: {len(flagged)} of {len(sheets['Orders'])} orders")
    if len(flagged):
        print(exec_report.for_terminal(flagged))
    path = args.out or ROOT / "data" / f"execution_{info['last_date']}.xlsx"
    exec_report.to_excel(sheets, exec_report.notes(info, db.utcnow()), path)
    print(f"wrote {path}")
    return 0


def cmd_risk(conn, catalog, args) -> int:
    """Positions, P&L, VaR and every limit alert for the simulated desk."""
    info = blotter.run_info(conn)
    if info is None:
        print("No simulated trades yet. Run `cplat simulate`.")
        return 1
    limits = load_limits()
    result = risk_run.run(conn, catalog, limits)
    sheets = risk_report.tables(risk_run.stored(conn), limits)
    last = result.daily.iloc[-1]
    print(SIMULATED)
    print(f"Risk at the close of {result.daily.index[-1].date()}: gross "
          f"${last.gross_value:,.0f}, net ${last.net_value:,.0f}, 1-day 99% VaR "
          f"${last.var_99:,.0f} ({last.var_99 / limits.var_99:.0%} of limit), cumulative "
          f"P&L ${last.cum_pnl:,.0f}")
    print(f"\nExposure\n{risk_report.for_terminal(sheets['Exposure'])}")
    print(f"\nAlerts by check\n{risk_report.for_terminal(sheets['Alerts by check'])}")
    rejected = sheets["Rejected orders"][["at_utc", "check_name", "entity", "detail"]]
    body = risk_report.for_terminal(rejected) if len(rejected) else "(none)"
    print(f"\nRejected at entry\n{body}")
    test = sheets["VaR backtest"].iloc[0]
    print(f"\nVaR backtest: loss exceeded VaR on {test.exceptions:.0f} of {test.days:.0f} "
          f"days (expected {test.expected:.1f}), Kupiec p = {test.kupiec_p:.2f}")
    shown = sheets["Stress tests"][["scenario", "pnl_worst", "worst_on", "futures_worst",
                                    "var_multiple", "daily_loss_use", "gross_use", "action"]]
    print(f"\nStress tests on the positions at that close\n{risk_report.for_terminal(shown)}")
    if result.replay_mismatches:
        print(f"Replay disagrees with the simulator on {result.replay_mismatches}",
              file=sys.stderr)
        return 1
    path = args.out or ROOT / "data" / f"risk_{info['last_date']}.xlsx"
    risk_report.to_excel(sheets, risk_report.notes(info, db.utcnow()), path)
    print(f"wrote {path}")
    return 0


def cmd_margin(conn, catalog, args) -> int:
    """Margin on the simulated desk's futures, reconciled with the clearing broker."""
    info = blotter.run_info(conn)
    if info is None:
        print("No simulated trades yet. Run `cplat simulate`.")
        return 1
    try:
        result = margin_run.run(conn, catalog)
    except ValueError as exc:
        print(exc)
        return 1
    stored = margin_run.stored(conn)
    sheets = margin_report.tables(stored, result.score)
    run = stored["run"].iloc[0]
    print(SIMULATED)
    print(f"Margin at {run.clearer}, statement dates {run.first_date} to {run.last_date} "
          f"({run.days} dates). Initial margin rates are estimates, not the exchange's.")
    print(f"\nBy account, last statement\n{margin_report.for_terminal(sheets['Summary'])}")
    rates = sheets["Margin rates"]
    latest = rates.sort_values("effective_from").groupby("symbol").tail(1)
    print("\nInitial margin per contract in force\n" + margin_report.for_terminal(
        latest[["symbol", "effective_from", "price", "move_99", "initial_margin"]]))
    print(f"\nBreaks by category\n{margin_report.for_terminal(sheets['Breaks by category'])}")
    columns = ["date", "account_id", "call", "fcm_call", "difference"]
    shown = sheets["Disputed calls"][columns].head(10)
    print(f"\nLatest disputed calls ({len(sheets['Disputed calls'])} in all)\n"
          f"{margin_report.for_terminal(shown) if len(shown) else '(none)'}")
    totals = result.score[["expected", "found", "missed", "unexplained"]].sum()
    print(f"\nReconciliation check (simulation only): {totals.found} of {totals.expected} "
          f"expected breaks found exactly, {totals.missed} missed, {totals.unexplained} "
          "without cause")
    path = args.out or ROOT / "data" / f"margin_{run.last_date}.xlsx"
    margin_report.to_excel(sheets, margin_report.notes(stored, info, db.utcnow()), path)
    print(f"wrote {path}")
    return 0


def cmd_model(conn, catalog, args) -> int:
    """Driver-based models of the listed producers, from their SEC filings."""
    if not catalog.companies:
        print("No companies in the catalog.")
        return 1
    try:
        valuations = equity_model.run(conn, catalog)
    except ValueError as exc:
        print(exc)
        return 1
    sheets = equity_report.tables(valuations)
    print("Company models from SEC filings and real prices. Forecast: one year at today's "
          "front-month price, production flat.")
    summary = sheets["Summary"]
    shown = ["ticker", "benchmark", "benchmark_price", "share_price", "eps", "pe",
             "fcf_yield", "ev_ebitda", "fcf_breakeven", "implied_benchmark",
             "model_elasticity", "beta"]
    print(f"\nAgainst the market\n{equity_report.for_terminal(summary[shown])}")
    print(f"\nDrivers\n{equity_report.for_terminal(sheets['Drivers'])}")
    test = sheets["Backtest"]
    by = test.groupby("ticker")[["sales_error", "ebitda_error", "naive_ebitda_error"]]
    print("\nBacktest: median absolute error, each year from the year before")
    print(equity_report.for_terminal(by.agg(lambda e: e.abs().median()).reset_index()))
    checks = sheets["Data checks"]
    print(f"\nData checks: {len(checks)} corrections or exclusions (see the workbook)")
    last = max(v.market["share_date"] for v in valuations)
    path = args.out or ROOT / "data" / f"model_{last}.xlsx"
    equity_report.to_excel(sheets, equity_report.notes(db.utcnow()), path)
    print(f"wrote {path}")
    return 0


def cmd_options(conn, catalog, args) -> int:
    """Implied volatility, skew and the implied earnings move, from option quotes."""
    if not catalog.companies:
        print("No companies in the catalog.")
        return 1
    try:
        views = equity_options.run(conn, catalog)
    except ValueError as exc:
        print(exc)
        return 1
    sheets = options_report.tables(views)
    print("Options on the modeled companies' shares: real quotes, one snapshot a trading "
          "day. Next earnings estimated from the release a year earlier.")
    summary = sheets["Summary"]
    shown = ["ticker", "snapshot", "next_earnings", "pre_expiry", "pre_atm", "post_expiry",
             "post_atm", "expected_move", "expected_move_low", "expected_move_high",
             "mean_past_move", "implied_vs_past", "post_rr25"]
    print(f"\nAround the next earnings\n{options_report.for_terminal(summary[shown])}")
    term = sheets["Term structure"]
    print("\nTerm structure\n" + options_report.for_terminal(term[[
        "ticker", "expiry", "days", "atm", "half_spread", "put25", "call25", "rr25",
        "spans_earnings"]]))
    checks = sheets["Data checks"]
    print(f"\nData checks: {len(checks)} expiries left out or flagged (see the workbook)")
    last = max(v.surface.day for v in views)
    path = args.out or ROOT / "data" / f"options_{last}.xlsx"
    options_report.to_excel(sheets, options_report.notes(db.utcnow()), path)
    print(f"wrote {path}")
    return 0
def cmd_backtest(conn, catalog, args) -> int:
    """Signals from fundamentals and prices, traded on the futures, net of costs."""
    try:
        bt = backtest_run.run(conn, catalog, args.as_of)
    except ValueError as exc:
        print(exc)
        return 1
    sheets = backtest_report.tables(bt)
    print(f"Signal backtests on real data, {bt.start.date()} to {bt.end.date()}, net of "
          "costs, each sized to 10% volatility. Data used only once published.")
    summary = sheets["Summary"]
    shown = ["strategy", "ann_return", "ann_vol", "sharpe", "t_stat", "max_drawdown",
             "hit_rate", "time_long", "cost_drag", "long_only_sharpe", "corr_long_only"]
    print(f"\nPerformance\n{backtest_report.for_terminal(summary[shown])}")
    print(f"\nRobustness: Sharpe ratio\n{backtest_report.for_terminal(sheets['Robustness'])}")
    print(f"\nRoll gap: sessions skipped around expiries, had positions held contract 2 "
          f"({backtest_report.gap_coverage(bt)})\n"
          f"{backtest_report.for_terminal(sheets['Roll gap'])}")
    print(f"\nLatest signals\n{backtest_report.for_terminal(sheets['Latest signals'])}")
    path = args.out or ROOT / "data" / f"backtest_{bt.end.date()}.xlsx"
    backtest_report.to_excel(sheets, backtest_report.notes(bt, db.utcnow()), path)
    print(f"wrote {path}")
    return 0


def cmd_forecast(conn, catalog, args) -> int:
    """Next week's gas storage change from the weather, and how past forecasts did."""
    try:
        fc = forecast_storage.run(conn, catalog, args.as_of)
    except ValueError as exc:
        print(exc)
        return 1
    sheets = forecast_report.tables(fc)
    print("Gas storage forecast from real data: EIA storage and NOAA degree days. Each past "
          "forecast made the Wednesday before its report.")
    print(f"\nNext report\n{forecast_report.for_terminal(sheets['Next report'])}")
    accuracy = sheets["Accuracy"]
    print(f"\nAccuracy, {len(fc.history)} weeks from {fc.history.index[0].date()}\n"
          f"{forecast_report.for_terminal(accuracy)}")
    print(f"\nModel, latest fit\n{forecast_report.for_terminal(sheets['Model'])}")
    week = fc.next_week["week"] if fc.next_week else fc.history.index[-1].date()
    path = args.out or ROOT / "data" / f"forecast_{week}.xlsx"
    forecast_report.to_excel(sheets, forecast_report.notes(fc, db.utcnow()), path)
    print(f"wrote {path}")
    return 0


def cmd_curves(conn, catalog, args) -> int:
    """Each future's curve: contango or backwardation, carry, spreads and how it moved."""
    try:
        c = curves_curve.run(conn, catalog, args.as_of)
    except ValueError as exc:
        print(exc)
        return 1
    sheets = curves_report.tables(c)
    places = curves_report.decimals(c)
    print(f"Futures curves from real settlements, {c.last.date()}.")
    print(f"\nStructure\n{curves_report.for_terminal(sheets['Structure'], places)}")
    print(f"\nSpreads, front minus later month\n"
          f"{curves_report.for_terminal(sheets['Spreads'], places)}")
    shown = sheets["Curves"]
    shown = shown[shown.position.isin([1, 2, 3, 7, 13])]
    print("\nCurves and their moves\n" + curves_report.for_terminal(
        shown[["symbol", "contract", "position", "price", "chg_week_ago", "chg_month_ago",
               "chg_year_ago"]], places))
    path = args.out or ROOT / "data" / f"curves_{c.last.date()}.xlsx"
    curves_report.to_excel(sheets, curves_report.notes(c, db.utcnow()), path)
    print(f"wrote {path}")
    return 0


def cmd_report(conn, catalog, args) -> int:
    """The weekly report: one static HTML page on the week to the latest close."""
    try:
        report = weekly.build(conn, catalog, db.utcnow())
    except ValueError as exc:
        print(exc)
        return 1
    print(f"Weekly report, week to {report.end} (changes from the close on {report.start})")
    for line in report.highlights:
        print(f"- {line}")
    path = weekly_page.write(report, args.out or ROOT / "data" / "site")
    print(f"wrote {path}")
    return 0


def cmd_dashboard(conn, catalog, args) -> int:
    """Start the Streamlit dashboard on the same store. Stops with Ctrl+C."""
    app = Path(__file__).with_name("dashboard") / "app.py"
    # Local only. Headless skips Streamlit's first-run email prompt and prints the URL.
    command = [sys.executable, "-m", "streamlit", "run", str(app),
               "--server.address", "localhost", "--server.headless", "true"]
    if args.port:
        command += ["--server.port", str(args.port)]
    conn.close()  # the dashboard opens its own read-only connections
    return subprocess.call(command, cwd=ROOT)


COMMANDS = {
    "refresh": cmd_refresh, "check": cmd_check, "status": cmd_status,
    "fundamentals": cmd_fundamentals, "prices": cmd_prices, "export": cmd_export,
    "dashboard": cmd_dashboard, "simulate": cmd_simulate, "blotter": cmd_blotter,
    "reconcile": cmd_reconcile, "execution": cmd_execution, "risk": cmd_risk,
    "margin": cmd_margin,
    "model": cmd_model, "options": cmd_options, "backtest": cmd_backtest,
    "forecast": cmd_forecast, "curves": cmd_curves, "report": cmd_report,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cplat", description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--as-of", type=date.fromisoformat, metavar="YYYY-MM-DD",
                        help="use only data published by this date (analytics commands)")
    parser.add_argument("--out", type=Path,
                        help="export, reconcile, execution, risk, margin, model, options, "
                        "backtest, forecast, curves: workbook path; report: directory "
                        "for index.html (default data/site)")
    parser.add_argument("--port", type=int, help="dashboard: port to serve on")
    parser.add_argument("--seed", type=int, help="simulate: random seed (default 7)")
    args = parser.parse_args(argv)
    catalog = load_catalog()
    conn = db.connect(db_path())
    try:
        db.init(conn, catalog)
        return COMMANDS[args.command](conn, catalog, args)
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
