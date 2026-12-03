from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import NOW, seed
from streamlit.testing.v1 import AppTest

from commodity_platform import db, prices, quality
from commodity_platform.config import load_catalog
from commodity_platform.dashboard import charts, tables
from commodity_platform.dashboard import data as dd

APP = str(Path(dd.__file__).with_name("app.py"))


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    """A seeded file database with one quality run, as the dashboard would find it."""
    path = tmp_path_factory.mktemp("store") / "platform.db"
    catalog = load_catalog()
    conn = db.connect(path)
    db.init(conn, catalog)
    seed(conn, catalog)
    quality.run(conn, catalog, NOW)
    conn.close()
    return path


@pytest.fixture
def ro(store):
    conn = dd.connect_read_only(store)
    yield conn
    conn.close()


# --- data -----------------------------------------------------------------------------


def test_return_index_starts_at_100_and_carries_dropped_sessions():
    days = pd.bdate_range("2026-11-02", periods=5)
    returns = {"A": pd.Series([np.nan, 0.1, np.nan, -0.5, 0.2], days),
               "B": pd.Series(np.nan, days)}
    index = dd.return_indices(returns, days[1])
    assert index.index[0] == days[1] and list(index.columns) == ["A"]  # B has no returns
    assert index.A.tolist() == pytest.approx([100, 100, 50, 60])


def test_return_index_aligns_instruments_with_different_holidays():
    a = pd.Series([0.0, 0.1, 0.1], pd.to_datetime(["2026-11-25", "2026-11-26", "2026-11-27"]))
    b = pd.Series([0.0, 0.2], pd.to_datetime(["2026-11-25", "2026-11-27"]))  # 26th closed
    index = dd.return_indices({"A": a, "B": b}, pd.Timestamp("2026-11-25"))
    assert index.loc["2026-11-26", "B"] == 100  # level carried over the holiday
    assert index.loc["2026-11-27"].tolist() == pytest.approx([121, 120])


def test_rolling_vol_matches_the_price_summary(ro):
    catalog = load_catalog()
    snap = dd.load(ro, catalog, None)
    vol = dd.rolling_vol(snap.returns, pd.Timestamp("2026-01-01"))
    summary = prices.summary(ro, catalog)
    assert vol.iloc[-1].to_dict() == pytest.approx(summary.vol_20d.to_dict())


def test_load_respects_as_of(ro):
    snap = dd.load(ro, load_catalog(), date(2024, 6, 30))
    assert max(r.index[-1] for r in snap.returns.values()) <= pd.Timestamp("2024-06-30")
    for frame, _ in snap.seasonal.values():
        assert frame.index[-1] <= pd.Timestamp("2024-06-30")


def test_has_data(tmp_path, store):
    assert not dd.has_data(tmp_path / "missing.db")
    empty = tmp_path / "empty.db"
    conn = db.connect(empty)
    db.init(conn, load_catalog())
    conn.close()
    assert not dd.has_data(empty)
    assert dd.has_data(store)


def test_store_is_opened_read_only(ro):
    with pytest.raises(Exception, match="readonly"):
        ro.execute("DELETE FROM daily_bars")


def test_latest_check_and_summary(ro):
    ran_at, findings = dd.latest_check(ro)
    assert ran_at == db.stamp(NOW)
    summary = dd.findings_summary(findings)
    assert summary["count"].sum() == len(findings)
    assert list(summary.index) == list(range(len(summary)))


def test_freshness_shows_a_failed_latest_attempt(conn, catalog):
    for status, at in [("ok", "2026-12-01T18:00:00Z"), ("failed", "2026-12-02T18:00:00Z")]:
        conn.execute(
            "INSERT INTO ingestion_runs (dataset, entity, started_at, finished_at, status, "
            "error) VALUES ('daily_bars', 'CL', ?, ?, ?, ?)",
            (at, at, status, "HTTPError: 429" if status == "failed" else None))
    row = dd.freshness(conn, catalog).set_index("entity").loc["CL"]
    assert row.last_attempt == "failed" and row.error == "HTTPError: 429"
    assert row.last_success == "2026-12-01T18:00:00Z"
    assert row["name"] == "WTI crude, front month"


# --- tables ---------------------------------------------------------------------------


def shown(styler) -> list[list[str]]:
    """The displayed cells, header row first."""
    return [line.split("|") for line in styler.to_string(delimiter="|").splitlines()]


def test_formats_follow_the_field_and_size():
    frame = pd.DataFrame({
        "close": [3.485, 86.41], "ret_1d": [0.0312, np.nan], "vs_avg": [12.5, -1234.5],
        "sessions_dropped_1y": [12, 25],
    }, index=pd.Index(["NG", "CL"], name="symbol"))
    header, ng, cl = shown(tables.styled(frame, scale_by_row=True))
    assert header[1:] == ["Symbol", "Close", "1d", "vs 5y avg", "Roll sessions dropped 1y"]
    assert ng[1:] == ["NG", "3.485", "+3.1%", "+12.50", "12"]
    assert cl[1:] == ["CL", "86.41", "–", "-1,234", "25"]


def test_balance_rows_are_labeled_and_signed():
    frame = pd.DataFrame({"2026-11-20": [14065.0, 346.2, -1.29]},
                         index=pd.Index(["production", "implied_stock_change",
                                         "difference_vs_eia"], name="Week ending"))
    header, *rows = shown(tables.styled(frame, rows_are_fields=True))
    assert header[1:] == ["Week ending", "2026-11-20"]
    assert [r[1:] for r in rows] == [["Production", "14,065"],
                                     ["Implied stock change", "+346.2"],
                                     ["Computed − published", "-1.29"]]


def test_timestamps_and_missing_text_are_tidied():
    frame = pd.DataFrame({"finished_at": ["2026-12-02T18:24:35Z"], "error": [None]})
    out = tables.styled(frame).data
    assert out.iloc[0].tolist() == ["2026-12-02 18:24", ""]


# --- charts ---------------------------------------------------------------------------


def test_colour_follows_the_instrument_not_the_selection():
    everything = ["CL", "BZ", "NG", "USO", "UNG", "XLE"]
    scale = charts.symbol_scale(everything, ["NG", "XLE"]).to_dict()
    assert scale["domain"] == ["NG", "XLE"]
    assert scale["range"] == [charts.SERIES[2], charts.SERIES[5]]


def test_every_chart_compiles():
    days = pd.bdate_range("2026-01-01", periods=30)
    wide = pd.DataFrame({"CL": np.linspace(100, 110, 30), "BZ": 100.0}, days)
    seasonal = pd.DataFrame({"value": 1.0, "avg_5y": 1.0, "min_5y": 0.5, "max_5y": 1.5}, days)
    corr = pd.DataFrame([[1, -0.2], [-0.2, 1]], ["CL", "NG"], ["CL", "NG"])
    for chart in (
        charts.lines(wide, "Index", ",.1f", charts.symbol_scale(["CL", "BZ"], ["CL", "BZ"])),
        charts.seasonal(seasonal, "kbbl", "Crude stocks"),
        charts.correlation(corr),
        charts.bars_with_limits(wide.CL - 105, "Difference", 5.0),
    ):
        spec = chart.to_dict()
        assert spec["layer"]


# --- the page -------------------------------------------------------------------------


def run_app(monkeypatch, path) -> AppTest:
    monkeypatch.setenv("COMMODITY_DB", str(path))
    return AppTest.from_file(APP, default_timeout=60).run()


def test_page_renders_every_tab(monkeypatch, store):
    at = run_app(monkeypatch, store)
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Markets", "Fundamentals", "Data quality"]
    labels = [m.label for m in at.metric]
    assert {"WTI", "Brent", "Henry Hub gas", "Errors", "Warnings"} <= set(labels)
    assert len(at.dataframe) >= 7


def test_page_as_of_an_earlier_date(monkeypatch, store):
    at = run_app(monkeypatch, store)
    at.toggle(key="point_in_time").set_value(True).run()
    at.date_input(key="as_of").set_value(date(2024, 6, 28)).run()
    assert not at.exception
    assert "as of 2024-06-28" in at.caption[0].value
    assert at.metric[0].help.endswith(
        "blank on a roll session, where no like-for-like return exists.")
    assert "Close on 2024-06-28" in at.metric[0].help


def test_page_before_any_data_offers_a_download(monkeypatch, tmp_path):
    at = run_app(monkeypatch, tmp_path / "none.db")
    assert not at.exception
    assert "No market data is stored yet" in at.info[0].value
    assert at.button[0].label == "Download data"
    assert not (tmp_path / "none.db").exists()  # nothing written until asked
