"""Everything the dashboard shows, as plain DataFrames. No Streamlit here, so it is testable.

The dashboard only reads. Refreshing and checking stay with `cplat refresh` and `cplat check`.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from .. import fundamentals as fu
from .. import prices, reports
from ..config import Catalog
from ..curves import curve
from ..forecast import storage

WINDOWS = {"1M": 1, "3M": 3, "6M": 6, "1Y": 12, "3Y": 36, "5Y": 60}
# Short names for tiles and selectors.
SHORT = {"CL": "WTI", "BZ": "Brent", "NG": "Henry Hub gas", "HO": "NY Harbor diesel",
         "USO": "Crude ETF (USO)",
         "UNG": "Gas ETF (UNG)", "XLE": "Energy equities (XLE)"}
# The weekly series shown as headline figures.
HEADLINE = ["WCESTUS1", "W_EPC0_SAX_YCUOK_MBBL", "NW2_EPG0_SWO_R48_BCF", "WDISTUS1",
            "WCRFPUS2"]


def connect_read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def has_data(path: Path) -> bool:
    """True once a refresh has stored prices and fundamentals."""
    if not path.exists():
        return False
    conn = connect_read_only(path)
    try:
        return all(
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (t,)
            ).fetchone()
            and conn.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone()
            for t in ("daily_bars", "observations")
        )
    finally:
        conn.close()


def latest_date(conn: sqlite3.Connection) -> date:
    """The newest date in the store: the default and upper bound for `as_of`."""
    row = conn.execute(
        "SELECT max(d) FROM (SELECT max(trade_date) d FROM daily_bars "
        "UNION ALL SELECT max(period_end) FROM observations)"
    ).fetchone()
    return date.fromisoformat(row[0])


@dataclass
class Snapshot:
    """One cached read of the store, at one `as_of`."""

    as_of: date | None
    tables: dict[str, pd.DataFrame]
    returns: dict[str, pd.Series]  # each on its own instrument's sessions
    seasonal: dict[str, tuple[pd.DataFrame, str]]
    freshness: pd.DataFrame
    check_ran_at: str | None
    findings: pd.DataFrame
    revisions: pd.DataFrame
    forecast: storage.Forecast | None = None
    forecast_error: str | None = None
    curves: curve.Curves | None = None
    curves_error: str | None = None


def load(conn: sqlite3.Connection, catalog: Catalog, as_of: date | None) -> Snapshot:
    meta = {s.series_id: s for s in catalog.series}
    seasonal = {}
    for sid in [*fu.WEEKLY_SNAPSHOT, *fu.MONTHLY_SNAPSHOT]:
        values, unit = fu.display_series(conn, meta[sid], as_of)
        if not values.empty:
            seasonal[sid] = (fu.seasonal(values, meta[sid].frequency), unit)
    try:
        forecast, forecast_error = storage.run(conn, catalog, as_of), None
    except (ValueError, sqlite3.OperationalError) as exc:
        forecast, forecast_error = None, str(exc)
    try:
        curves, curves_error = curve.run(conn, catalog, as_of), None
    except (ValueError, sqlite3.OperationalError) as exc:
        curves, curves_error = None, str(exc)
    ran_at, findings = latest_check(conn)
    own_returns = {
        i.symbol: prices.daily_returns(prices.bars_as_of(conn, i.symbol, as_of), i)
        for i in catalog.instruments
    }
    return Snapshot(
        as_of=as_of,
        tables=reports.tables(conn, catalog, as_of),
        returns={k: r for k, r in own_returns.items() if len(r)},
        seasonal=seasonal,
        freshness=freshness(conn, catalog),
        check_ran_at=ran_at,
        findings=findings,
        revisions=revisions(conn),
        forecast=forecast,
        forecast_error=forecast_error,
        curves=curves,
        curves_error=curves_error,
    )


FORECAST_WEEKS = 104


def forecast_lines(fc: storage.Forecast, weeks: int = FORECAST_WEEKS) -> pd.DataFrame:
    """Actual, forecast and five-year average change over the last two years of reports."""
    h = fc.history.iloc[-weeks:]
    return pd.DataFrame({"Actual": h.actual, "Forecast": h.forecast,
                         "Five-year average": h.avg_5y_change})


def forecast_accuracy(fc: storage.Forecast) -> pd.DataFrame:
    """Mean absolute error in bcf, by method and season."""
    acc = storage.accuracy(fc.history)
    wide = acc.pivot(index="method", columns="season", values="mae")
    wide = wide.loc[["Model", "Five-year average", "Last week's miss again"],
                    ["All weeks", "Withdrawal (Nov-Mar)", "Injection (Apr-Oct)"]]
    wide.columns = ["all_weeks", "withdrawal", "injection"]
    return wide.reset_index()


def forecast_recent(fc: storage.Forecast, weeks: int = 8) -> pd.DataFrame:
    h = fc.history.iloc[-weeks:].iloc[::-1]
    out = h[["actual", "forecast", "avg_5y_change", "error", "naive_error", "hdd_dev",
             "cdd_dev"]].reset_index()
    out["week"] = out.week.dt.date
    return out


def window_start(last: pd.Timestamp, label: str) -> pd.Timestamp:
    return last - pd.DateOffset(months=WINDOWS[label])


def return_indices(returns: dict[str, pd.Series], start: pd.Timestamp) -> pd.DataFrame:
    """Growth of 100 from the last session on or before `start`, one column per symbol.

    Built from returns that skip rolls, so a contract switch is not shown as a move.
    A date one instrument did not trade carries its level forward.
    """
    returns = pd.concat(returns, axis=1)
    before = returns.index[returns.index <= start]
    base = before[-1] if len(before) else returns.index[0]
    window = returns[returns.index >= base]
    out = 100 * (1 + window.iloc[1:].fillna(0)).cumprod()
    out = pd.concat([pd.DataFrame(100.0, index=[base], columns=window.columns), out])
    # An instrument with no returns in the window has nothing to show.
    return out.loc[:, window.iloc[1:].notna().any()]


def rolling_vol(
    returns: dict[str, pd.Series], start: pd.Timestamp, window: int = 20
) -> pd.DataFrame:
    """Annualized volatility per instrument, on its own sessions as in the price summary."""
    vol = pd.concat({k: prices.realized_vol(r, window) for k, r in returns.items()}, axis=1)
    return vol[vol.index >= start].dropna(how="all", axis=1)


def latest_check(conn: sqlite3.Connection) -> tuple[str | None, pd.DataFrame]:
    """Findings of the most recent `cplat check`."""
    run = conn.execute("SELECT id, ran_at FROM quality_runs ORDER BY id DESC LIMIT 1").fetchone()
    columns = ["severity", "check_name", "entity", "period", "detail"]
    if run is None:
        return None, pd.DataFrame(columns=columns)
    frame = pd.read_sql(
        f"SELECT {', '.join(columns)} FROM quality_findings WHERE run_id = ? "
        "ORDER BY severity, check_name, entity, period DESC",
        conn, params=(run[0],),
    )
    return run[1], frame


def findings_summary(findings: pd.DataFrame) -> pd.DataFrame:
    columns = ["severity", "check_name", "entity", "count", "latest"]
    if findings.empty:
        return pd.DataFrame(columns=columns)
    grouped = findings.groupby(["severity", "check_name", "entity"])["period"]
    out = grouped.agg(count="size", latest="max").reset_index()
    out = out.sort_values(["severity", "count"], ascending=[True, False])
    return out[columns].reset_index(drop=True)


def freshness(conn: sqlite3.Connection, catalog: Catalog) -> pd.DataFrame:
    """Per dataset: newest stored period, the latest fetch attempt, and the last success."""
    runs = pd.read_sql(
        "SELECT dataset, entity, status, finished_at, error FROM ingestion_runs r "
        "WHERE id = (SELECT max(id) FROM ingestion_runs "
        "            WHERE dataset = r.dataset AND entity = r.entity)",
        conn,
    )
    ok = pd.read_sql(
        "SELECT dataset, entity, max(finished_at) AS last_success FROM ingestion_runs "
        "WHERE status = 'ok' GROUP BY dataset, entity",
        conn,
    )
    stored = pd.read_sql(
        "SELECT 'daily_bars' AS dataset, symbol AS entity, max(trade_date) AS latest_period "
        "FROM daily_bars GROUP BY symbol "
        "UNION ALL SELECT 'hourly_bars', symbol, max(start_utc) FROM hourly_bars GROUP BY symbol "
        "UNION ALL SELECT 'observations', series_id, max(period_end) FROM observations "
        "GROUP BY series_id "
        "UNION ALL SELECT 'degree_days', series, max(day) FROM degree_days GROUP BY series "
        # Contract months still to deliver: expired ones stay stored but are not fetched.
        "UNION ALL SELECT 'futures_bars', contract, max(trade_date) FROM futures_bars f "
        "GROUP BY contract HAVING max(delivery) >= (SELECT substr(max(trade_date), 1, 7) "
        "FROM futures_bars g WHERE g.root = f.root)",
        conn,
    )
    names = {i.symbol: i.name for i in catalog.instruments}
    names |= {s.series_id: s.name for s in catalog.series}
    names |= {"CONUS_HDD": "Heating degree days, US population-weighted",
              "CONUS_CDD": "Cooling degree days, US population-weighted"}
    months = pd.read_sql("SELECT DISTINCT contract, root, delivery FROM futures_bars", conn)
    roots = {i.symbol: i.name.split(",")[0] for i in catalog.instruments}
    names |= {r.contract: f"{roots.get(r.root, r.root)}, {pd.Timestamp(r.delivery):%b %Y}"
              for r in months.itertuples()}
    frame = stored.merge(runs, on=["dataset", "entity"], how="outer")
    frame = frame.merge(ok, on=["dataset", "entity"], how="left")
    frame.insert(2, "name", frame.entity.map(names))
    frame = frame.rename(columns={"status": "last_attempt", "finished_at": "last_attempt_at"})
    return frame.sort_values(["dataset", "entity"]).reset_index(drop=True)


def revisions(conn: sqlite3.Connection, limit: int = 500) -> pd.DataFrame:
    """The most recent changes a source made to numbers already stored."""
    return pd.read_sql(
        "SELECT detected_at, dataset, entity, period, field, old_value, new_value "
        "FROM revisions ORDER BY id DESC LIMIT ?",
        conn, params=(limit,),
    )
