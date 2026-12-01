from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from commodity_platform import db
from commodity_platform.ingestion import eia, market, runner

# A real EIA file (US government work, public domain).
EIA_FILE = (Path(__file__).parent / "fixtures" / "N5020US2.xls").read_bytes()
START = date(2010, 1, 1)
DAY = 86400


def payload(symbol, stamps, closes, interval="1d", **meta):
    n = len(stamps)
    return {"chart": {"error": None, "result": [{
        "meta": {"symbol": symbol, "currency": "USD", "dataGranularity": interval,
                 "exchangeTimezoneName": "America/New_York", **meta},
        "timestamp": stamps,
        "indicators": {
            "quote": [{"open": closes, "high": closes, "low": closes, "close": closes,
                       "volume": [10] * n}],
            "adjclose": [{"adjclose": closes}],
        },
    }]}}


def epoch(*args):
    return int(datetime(*args, tzinfo=UTC).timestamp())


# --- EIA ---

def test_eia_monthly_periods_are_month_ends(all_series):
    rows = {r["period_end"]: r["value"] for r in eia.parse(EIA_FILE, all_series["N5020US2"], START)}
    assert rows["2026-09-30"] == 3502704.0
    assert "2024-02-29" in rows
    assert min(rows) == "2010-01-31"


def test_eia_blank_cells_are_skipped(all_series):
    rows = eia.parse(EIA_FILE, all_series["N5020US2"], date(1973, 1, 1))
    assert rows[0]["period_end"] > "1973-01-31"  # the file's first row is blank


def test_eia_wrong_series_is_rejected(all_series):
    with pytest.raises(ValueError, match="expected series"):
        eia.parse(EIA_FILE, all_series["N9133US2"], START)


def test_eia_wrong_unit_is_rejected(all_series):
    with pytest.raises(ValueError, match="expected unit"):
        eia.parse(EIA_FILE, replace(all_series["N5020US2"], unit_text="Billion Cubic Feet"), START)


def test_eia_html_error_page_is_rejected(all_series):
    with pytest.raises(Exception, match="(?i)unsupported format|expected BOF"):
        eia.parse(b"<html>maintenance</html>", all_series["N5020US2"], START)


# --- market bars ---

def test_daily_excludes_the_session_in_progress(instruments):
    stamps = [epoch(2026, 11, 27, 5), epoch(2026, 11, 30, 5), epoch(2026, 12, 1, 5)]
    rows = market.parse_daily(payload("CL=F", stamps, [83.08, 82.4, 85.99]), instruments["CL"],
                              START, datetime(2026, 12, 1, 17, tzinfo=UTC))
    assert [r["trade_date"] for r in rows] == ["2026-11-27", "2026-11-30"]


def test_daily_cutoff_uses_exchange_time_not_utc(instruments):
    # 02:00 UTC on 2 Dec is still 1 Dec in New York, so the 1 Dec session is not final.
    rows = market.parse_daily(
        payload("CL=F", [epoch(2026, 11, 30, 5), epoch(2026, 12, 1, 5)], [1.0, 2.0]),
        instruments["CL"], START, datetime(2026, 12, 2, 2, tzinfo=UTC))
    assert [r["trade_date"] for r in rows] == ["2026-11-30"]


def test_negative_price_survives_and_filler_rows_do_not(instruments):
    stamps = [epoch(2020, 4, 20, 4), epoch(2020, 4, 21, 4)]
    rows = market.parse_daily(payload("CL=F", stamps, [-37.630001068, None]), instruments["CL"],
                              START, datetime(2026, 12, 1, tzinfo=UTC))
    assert [(r["trade_date"], r["close"]) for r in rows] == [("2020-04-20", -37.63)]


@pytest.mark.parametrize(
    "symbol, meta, message",
    [
        ("BZ=F", {}, "source returned"),
        ("CL=F", {"currency": "EUR"}, "currency"),
        ("CL=F", {"dataGranularity": "1mo"}, "asked for 1d"),
    ],
)
def test_unexpected_market_response_is_rejected(instruments, symbol, meta, message):
    with pytest.raises(ValueError, match=message):
        market.parse_daily(payload(symbol, [epoch(2026, 11, 30, 5)], [1.0], **meta),
                           instruments["CL"], START, datetime(2026, 12, 1, tzinfo=UTC))


def test_source_error_is_reported(instruments):
    bad = {"chart": {"result": None, "error": {"code": "Not Found"}}}
    with pytest.raises(ValueError, match="Not Found"):
        market.parse_daily(bad, instruments["CL"], START, datetime(2026, 12, 1, tzinfo=UTC))


def test_hourly_drops_live_bar_and_quote_snapshot(instruments):
    stamps = [epoch(2026, 12, 1, 15), epoch(2026, 12, 1, 16), epoch(2026, 12, 1, 16, 21) + 41,
              epoch(2026, 12, 1, 17)]
    rows = market.parse_hourly(payload("CL=F", stamps, [1.0, 2.0, 9.0, 3.0], "1h"),
                               instruments["CL"], datetime(2026, 12, 1, 17, 30, tzinfo=UTC))
    assert [r["start_utc"] for r in rows] == ["2026-12-01T15:00:00Z", "2026-12-01T16:00:00Z"]


# --- runner ---

def test_one_failed_source_does_not_block_the_rest(conn):
    def broken():
        raise RuntimeError("source down")

    jobs = [
        (db.OBSERVATIONS, "RWTC", broken),
        (db.OBSERVATIONS, "RBRTE", lambda: [{"period_end": "2026-01-02", "value": 80.0}]),
    ]
    results = list(runner.run(conn, jobs))
    assert [r.error for r in results] == ["RuntimeError: source down", None]
    log = conn.execute("SELECT entity, status, error FROM ingestion_runs ORDER BY id").fetchall()
    assert [tuple(r) for r in log] == [
        ("RWTC", "failed", "RuntimeError: source down"), ("RBRTE", "ok", None)]
    assert conn.execute("SELECT count(*) FROM observations").fetchone()[0] == 1


def test_every_catalog_entry_gets_a_job(catalog):
    made = {(d.table, e) for d, e, _ in runner.jobs(catalog, None, datetime.now(UTC))}
    assert len(made) == len(catalog.series) + 2 * len(catalog.instruments)
