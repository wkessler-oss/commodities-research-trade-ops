import io
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
import requests

from commodity_platform import cli, db
from commodity_platform.ingestion import eia, http, market, runner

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


def test_an_unreachable_best_effort_source_is_skipped_for_the_run(conn):
    calls = []

    def unreachable():
        calls.append("first")
        raise requests.ConnectionError("read timed out")

    def later():
        calls.append("second")
        return []

    jobs = [
        (db.OPTION_QUOTES, "AAA", unreachable),
        (db.OPTION_QUOTES, "BBB", later),
        (db.OBSERVATIONS, "RBRTE", lambda: [{"period_end": "2026-01-02", "value": 80.0}]),
    ]
    results = list(runner.run(conn, jobs))
    assert calls == ["first"]
    assert [r.best_effort for r in results] == [True, True, False]
    assert results[0].error == "ConnectionError: read timed out"
    assert results[1].error == runner.SKIPPED
    assert results[2].error is None
    log = conn.execute("SELECT entity, status FROM ingestion_runs ORDER BY id").fetchall()
    assert [tuple(r) for r in log] == [("AAA", "failed"), ("BBB", "failed"), ("RBRTE", "ok")]


def test_other_best_effort_errors_and_required_sources_are_not_skipped(conn):
    calls = []

    def fails(name, exc):
        def load():
            calls.append(name)
            raise exc
        return load

    jobs = [
        (db.OPTION_QUOTES, "AAA", fails("AAA", ValueError("bad chain"))),
        (db.OPTION_QUOTES, "BBB", fails("BBB", ValueError("bad chain"))),
        (db.OBSERVATIONS, "RWTC", fails("RWTC", requests.ConnectionError("down"))),
        (db.OBSERVATIONS, "RBRTE", fails("RBRTE", requests.ConnectionError("down"))),
    ]
    results = list(runner.run(conn, jobs))
    assert calls == ["AAA", "BBB", "RWTC", "RBRTE"]
    assert runner.SKIPPED not in [r.error for r in results]


@pytest.mark.parametrize(("errors", "code"), [
    ([None, None], 0),
    ([("option_quotes", True), None], 0),
    ([("observations", False), ("option_quotes", True)], 1),
])
def test_only_required_failures_fail_the_refresh(monkeypatch, capsys, errors, code):
    results = [runner.Result("daily_bars", "CL") if e is None
               else runner.Result(e[0], "X", error="ConnectionError: down", best_effort=e[1])
               for e in errors]
    monkeypatch.setattr(cli, "refresh", lambda conn, catalog: iter(results))
    assert cli.cmd_refresh(None, None, None) == code
    out = capsys.readouterr()
    assert ("best-effort job(s) failed" in out.out) == any(e and e[1] for e in errors)
    assert ("FAILED" in out.err) == (code == 1)


def test_the_session_names_the_client():
    agent = http.make_session().headers["User-Agent"]
    assert agent == http.USER_AGENT
    assert agent.startswith("commodities-research-platform/") and "Mozilla" not in agent


def test_every_catalog_entry_gets_a_job(catalog, monkeypatch):
    monkeypatch.delenv("SEC_CONTACT", raising=False)     # the 10-K file needs a contact
    made = {(d.table, e) for d, e, _ in runner.jobs(catalog, None, datetime.now(UTC))}
    per_company = ("sec_facts", "earnings_releases", "equity_bars", "option_quotes")
    # Plus one job for the bill rate that discounts option payoffs, one for each kind of
    # degree day, and one for each month of each futures curve.
    assert len(made) == (len(catalog.series) + 2 * len(catalog.instruments)
                         + len(per_company) * len(catalog.companies) + 1 + 2
                         + sum(i.curve_months for i in catalog.instruments))
    assert {("degree_days", "CONUS_HDD"), ("degree_days", "CONUS_CDD")} <= made
    # Each company: its SEC filings, its earnings releases, share prices and options.
    assert {(t, e) for t, e in made if t in per_company} == {
        (t, c.ticker) for c in catalog.companies for t in per_company}


# --- EIA weekly workbooks (many series per sheet) ---

class FakeSheet:
    def __init__(self, name, columns):
        self.name = name
        # Row 0 is a title row, row 1 the series ID, row 2 the header, then values.
        self.columns = [[], *(["", *c] for c in columns)]  # each c: [id, header, *values]
        self.nrows = max(len(c) for c in self.columns)
        self.ncols = len(self.columns)

    def cell_value(self, row, col):
        column = self.columns[col]
        return column[row] if row < len(column) else ""


class FakeBook:
    datemode = 0

    def __init__(self, *sheets):
        self._sheets = sheets
        dates = [46346.0, 46353.0]  # Excel serials: 2026-11-20, 2026-11-27
        for sheet in sheets:
            sheet.columns[0] = ["", "", "", *dates]
            sheet.nrows = max(len(c) for c in sheet.columns)

    def sheets(self):
        return self._sheets


ADJ_HEADER = "Weekly U.S. Unaccounted for Crude Oil  (Thousand Barrels per Day)"


def test_workbook_series_is_found_by_id_in_the_weekly_sheet(all_series):
    book = FakeBook(
        FakeSheet("Data 2", [["WCRFPUS2", "Weekly U.S. Field Production", 1.0, 2.0],
                             ["WCRAUUS2", ADJ_HEADER, -600.0, 749.0]]),
        FakeSheet("Data 3", [["WCRAUUS2", "4-Week Avg " + ADJ_HEADER[7:], 9.0, 9.0]]),
    )
    rows = eia.parse_book(book, all_series["WCRAUUS2"], START)
    assert rows == [{"period_end": "2026-11-20", "value": -600.0},
                    {"period_end": "2026-11-27", "value": 749.0}]


@pytest.mark.parametrize("columns", [[], [["WCRAUUS2", ADJ_HEADER, 1.0]] * 2])
def test_workbook_series_must_appear_exactly_once(all_series, columns):
    with pytest.raises(ValueError, match="once in psw01"):
        eia.parse_book(FakeBook(FakeSheet("Data 2", columns)), all_series["WCRAUUS2"], START)


def test_workbook_unit_is_checked(all_series):
    book = FakeBook(FakeSheet("Data 2", [["WCRAUUS2", ADJ_HEADER.replace("per Day", ""),
                                          1.0]]))
    with pytest.raises(ValueError, match="expected unit"):
        eia.parse_book(book, all_series["WCRAUUS2"], START)


def test_workbook_url(all_series):
    class Session:
        def get(self, url, params, timeout):
            self.url = url
            return type("R", (), {"raise_for_status": lambda s: None, "content": b"x"})()

    session = Session()
    eia.fetch(session, all_series["WCRAUUS2"])
    assert session.url == "https://ir.eia.gov/wpsr/psw01.2.xlsx"


def test_xlsx_workbook_is_read_like_xls(all_series, tmp_path):
    """EIA's .xlsx weekly workbook: real dates in column A, units in lower case."""
    from openpyxl import Workbook

    book = Workbook()
    book.active.title = "Contents"
    for name, prefix in (("Data 2", "Weekly"), ("Data 3", "4-Week Avg")):
        sheet = book.create_sheet(name)
        sheet.append(["Back to Contents", "Data 2: Supply"])
        sheet.append(["Sourcekey", "WCRAUUS2"])
        sheet.append(["Date", f"{prefix} U.S. Unaccounted for Crude Oil  (thousand barrels "
                              "per day)"])
        sheet.append([datetime(2026, 11, 20), -600])
        sheet.append([datetime(2026, 11, 27), None])          # not yet published
        sheet.append([datetime(2026, 12, 4), 749.5])
    buffer = io.BytesIO()
    book.save(buffer)
    rows = eia.parse(buffer.getvalue(), all_series["WCRAUUS2"], START)
    assert rows == [{"period_end": "2026-11-20", "value": -600.0},
                    {"period_end": "2026-12-04", "value": 749.5}]
