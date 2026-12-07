import io
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import NOW, put_hourly, seed
from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest

from commodity_platform import db, prices, quality
from commodity_platform.config import load_catalog
from commodity_platform.dashboard import charts, tables
from commodity_platform.dashboard import data as dd
from commodity_platform.dashboard import desk as dk
from commodity_platform.recon import run as recon_run
from commodity_platform.trading import simulate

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


# Error rates well above the defaults, so a short run has every kind of break.
NOISY = simulate.Params(sessions=30, missing_confirm_rate=0.05, settle_fail_rate=0.15,
                        broker_error_rate=0.15, no_reference_rate=0.06, duplicate_rate=0.04,
                        unknown_trade_rate=0.2, custodian_error_rate=0.3)


def build_desk(path, reconcile: bool):
    catalog = load_catalog()
    conn = db.connect(path)
    db.init(conn, catalog)
    seed(conn, catalog)
    quality.run(conn, catalog, NOW)
    rng = np.random.default_rng(3)
    for i in catalog.instruments:
        put_hourly(conn, i.symbol, "2026-10-01", "2026-11-30", i.asset_class == "etf", rng)
    simulate.simulate(conn, catalog, NOISY)
    if reconcile:
        recon_run.reconcile_all(conn)
    conn.close()
    return path


@pytest.fixture(scope="module")
def desk_store(tmp_path_factory):
    """A store with a simulated desk and its reconciliation."""
    return build_desk(tmp_path_factory.mktemp("desk") / "platform.db", reconcile=True)


@pytest.fixture(scope="module")
def desk(desk_store):
    conn = dd.connect_read_only(desk_store)
    yield dk.load(conn)
    conn.close()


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


def test_desk_is_none_until_simulated(ro):
    assert dk.load(ro) is None


def test_desk_headline_and_weekly_value(desk):
    h = dk.headline(desk)
    assert h["orders"] == len(desk.orders)
    # Fill rate by quantity, not by order, over orders sent: a rejected order never was.
    sent = desk.orders[desk.orders.status != "REJECTED"]
    assert h["rejected"] == len(desk.orders) - len(sent)
    assert h["fill_rate"] == pytest.approx(sent.filled.sum() / sent.quantity.sum())
    assert h["fill_rate"] < (sent.filled > 0).mean()
    assert h["notional"] == pytest.approx(desk.trades.notional.sum())
    assert h["awaiting_confirmation"] == (desk.trades.status == "ALLOCATED").sum() > 0
    weekly = dk.weekly_notional(desk.trades, ["CL", "BZ", "NG", "USO", "UNG", "XLE"])
    assert list(weekly.columns) == ["CL", "BZ", "NG", "USO", "UNG", "XLE"]  # catalog order
    assert weekly.to_numpy().sum() == pytest.approx(desk.trades.notional.sum())
    assert (weekly.index.day_of_week == 4).all()                              # week to Friday
    lifecycle = dk.lifecycle_table(desk.status)
    assert lifecycle.n.sum() == len(desk.orders) + len(desk.trades)
    assert lifecycle.entity.tolist()[0] == "order"


def test_blotter_filters_and_audit_trail(desk):
    shown = dk.filter_trades(desk.trades, ["USO"], ["SETTLED"], ["ACC-ELS", "ACC-MAC"])
    assert len(shown) and set(shown.symbol) == {"USO"} and set(shown.status) == {"SETTLED"}
    assert shown.trade_date.is_monotonic_decreasing
    alloc = shown.alloc_id.iloc[0]
    order_id = dk.order_of(alloc)
    trail = dk.trail(desk, order_id)
    # The ledger writes one allocation's events before the next's; the trail is by time.
    assert all(dk.trail(desk, o).at_utc.is_monotonic_increasing for o in desk.orders.order_id)
    assert set(trail.entity_id) >= {order_id, alloc}
    assert trail.entity_id.str.startswith(order_id).all()
    assert dk.order_of("ORD-20261127-012-A3") == "ORD-20261127-012"


def test_break_views_match_the_stored_results(desk):
    breaks, daily = desk.recon["breaks"], desk.recon["daily"]
    over_time = dk.open_over_time(daily)
    assert list(over_time.columns) == ["Broker breaks", "Custodian breaks", "Exceptions"]
    is_open = breaks.status == "OPEN"
    last = over_time.iloc[-1]
    assert last["Broker breaks"] == (is_open & (breaks.kind == "break")
                                     & (breaks.source == "BROKER")).sum()
    assert last["Exceptions"] == (is_open & (breaks.kind == "exception")).sum()
    counts = dk.category_counts(breaks)
    assert counts.raised.sum() == (breaks.kind == "break").sum()
    assert counts.total.is_monotonic_decreasing
    assert dk.label("MISSING_AT_BROKER") == "Missing at broker"
    h = dk.break_headline(desk)
    open_breaks = breaks[is_open & (breaks.kind == "break")]
    assert h["open_breaks"] == len(open_breaks)
    assert 0 < h["stale"] == (open_breaks.age_days > 5).sum() < len(open_breaks)
    trades = desk.recon["trades"]
    for source, key in (("BROKER", "clean_broker"), ("CUSTODIAN", "clean_custodian")):
        mine = trades[trades.source == source]
        assert h[key] == pytest.approx(mine.clean_first_time.mean())
    # Custodian breaks can come after the first recon (a late status), so the two differ.
    custodian = trades[trades.source == "CUSTODIAN"]
    assert h["clean_custodian"] != pytest.approx(1 - custodian.ever_broken.mean())
    assert desk.recon["score"].missed.sum() == desk.recon["score"].unexplained.sum() == 0


def test_records_behind_a_break(desk):
    breaks = desk.recon["breaks"]
    corrected = breaks[(breaks.category == "PRICE") & (breaks.status == "RESOLVED")].iloc[0]
    records = dk.records_for(desk, corrected)
    # The wrong price, then the correction that resolved the break.
    assert (records.ext_ref == corrected.ext_ref).all() and records.version.tolist()[:2] == [1, 2]
    assert str(records.price.iloc[0]) != str(records.price.iloc[1])
    assert records.received_utc.iloc[1][:10] < corrected.resolved_on + "T06:00"
    # For a record the broker sent late, the record quoting the trade is shown.
    late = breaks[(breaks.category == "MISSING_AT_BROKER") & (breaks.status == "RESOLVED")]
    found = dk.records_for(desk, late.iloc[0])
    assert (found.client_ref == late.iloc[0].alloc_id).all() and len(found)
    unknown = breaks[breaks.category == "NOT_ON_BLOTTER"].iloc[0]
    assert dk.records_for(desk, unknown).ext_ref.eq(unknown.ext_ref).all()


def test_workbook_download(desk):
    book = load_workbook(io.BytesIO(dk.workbook(desk, NOW)))
    assert book["Notes"]["A2"].value == "SIMULATED"
    assert {"Summary", "Open items", "Engine check"} <= set(book.sheetnames)


# --- tables ---------------------------------------------------------------------------


def test_desk_formats():
    frame = pd.DataFrame({"quantity": [5.0, 24200.0], "price": [80.123456, 3.2],
                          "fill_rate": [0.879, 1.0], "difference": [-0.004971, 200.0],
                          "notional": [400617.3, 77440.0]})
    _, a, b = shown(tables.styled(frame))
    assert a[1:] == ["5", "80.1235", "87.9%", "-0.0050", "400,617"]
    assert b[1:] == ["24,200", "3.2000", "100.0%", "+200.0000", "77,440"]


def test_card_leaves_out_empty_fields():
    row = pd.Series({"order_id": "O1", "limit_price": np.nan, "quantity": 300.0,
                     "avg_price": 90.0, "fills": 2, "arrival_utc": "2026-12-01T14:31:00Z",
                     "contract": None})
    out = tables.card(row)
    assert out.values.tolist() == [["Order", "O1"], ["Quantity", "300"],
                                   ["Average price", "90.0000"], ["Fills", "2"],
                                   ["Arrived (UTC)", "2026-12-01 14:31"]]


def test_stale_rows_are_shaded():
    frame = pd.DataFrame({"break_id": ["B1", "B2", "B3"], "age_days": [9, 1, 6]})
    html = tables.highlight(tables.styled(frame), frame.age_days > 5).to_html()
    # One CSS rule carries the shade; it names every cell of rows 0 and 2, and no others.
    rule = next(r for r in html.split("}") if tables.STALE in r)
    assert set(re.findall(r"_row(\d+)_col\d+", rule)) == {"0", "2"}
    assert len(re.findall(r"_row\d+_col\d+", rule)) == 4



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
        charts.stacked_bars(wide, "USD", ",.0f", charts.symbol_scale(["CL", "BZ"],
                                                                     ["CL", "BZ"])),
        charts.category_bars(pd.DataFrame({"label": ["Price", "Price"],
                                           "source": ["Broker", "Custodian"],
                                           "raised": [3, 1], "total": [4, 4]}),
                             charts.named_scale(["Broker", "Custodian"])),
    ):
        spec = chart.to_dict()
        assert spec.get("layer") or spec.get("mark")


# --- the page -------------------------------------------------------------------------


def run_app(monkeypatch, path) -> AppTest:
    monkeypatch.setenv("COMMODITY_DB", str(path))
    return AppTest.from_file(APP, default_timeout=60).run()


def test_page_renders_every_tab(monkeypatch, store):
    at = run_app(monkeypatch, store)
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Markets", "Fundamentals", "Trades", "Breaks",
                                          "Data quality"]
    labels = [m.label for m in at.metric]
    assert {"WTI", "Brent", "Henry Hub gas", "Errors", "Warnings"} <= set(labels)
    assert len(at.dataframe) >= 7
    # Nothing simulated in this store: both desk tabs say so, and say how.
    assert sum("Simulated" in w.value for w in at.warning) == 2
    assert any("Run `uv run cplat simulate`" in i.value for i in at.info)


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


def test_trades_and_breaks_tabs(monkeypatch, desk_store, desk):
    at = run_app(monkeypatch, desk_store)
    assert not at.exception
    labels = {m.label for m in at.metric}
    assert {"Orders", "Fill rate", "Awaiting confirmation", "Open breaks",
            "Clean first time, broker", "Open exceptions"} <= labels
    assert all(w.value.startswith("**Simulated.**") for w in at.warning)
    # The blotter follows its filters.
    at.multiselect(key="desk_symbols").set_value(["NG"]).run()
    assert not at.exception
    count = (desk.trades.symbol == "NG").sum()
    assert any(c.value.startswith(f"{count:,} of {len(desk.trades):,} allocations")
               for c in at.caption)
    # Drill into another order and another break.
    at.selectbox(key="desk_order").set_value(desk.orders.order_id.iloc[0]).run()
    breaks = desk.recon["breaks"]
    at.selectbox(key="break_id").set_value(
        breaks[breaks.category == "PRICE"].break_id.iloc[0]).run()
    assert not at.exception
    assert any("Of " in c.value and "missed 0" in c.value for c in at.caption)


def test_breaks_tab_before_reconciliation(monkeypatch, tmp_path):
    at = run_app(monkeypatch, build_desk(tmp_path / "platform.db", reconcile=False))
    assert not at.exception
    assert any("Not reconciled yet" in i.value for i in at.info)
