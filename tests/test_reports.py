from datetime import UTC, date, datetime

import pandas as pd
import pytest
from conftest import seed
from openpyxl import load_workbook

from commodity_platform import cli, db, reports


@pytest.fixture
def db_file(tmp_path, monkeypatch, catalog):
    path = tmp_path / "platform.db"
    conn = db.connect(path)
    db.init(conn, catalog)
    seed(conn, catalog)
    conn.close()
    monkeypatch.setenv("COMMODITY_DB", str(path))
    return path


def test_tables_cover_every_sheet(seeded, catalog):
    sheets = reports.tables(seeded, catalog)
    assert set(sheets) == {
        "Weekly snapshot", "Monthly snapshot", "Crude balance", "Gas balance",
        "Distillate balance", "Crude stocks vs 5y", "Gas storage vs 5y",
        "Distillate stocks vs 5y", "Distillate cover vs 5y", "Prices", "Correlation 1y",
        "Brent-WTI spread", "Diesel crack"}
    assert all(len(frame) for frame in sheets.values())


def test_tables_respect_as_of(seeded, catalog):
    sheets = reports.tables(seeded, catalog, as_of=date(2024, 6, 30))
    assert sheets["Crude balance"].index[-1] <= pd.Timestamp("2024-06-30")
    assert sheets["Gas balance"].index[-1] <= pd.Timestamp("2024-04-30")  # 65-day lag
    assert (sheets["Prices"].date <= date(2024, 6, 30)).all()


def test_excel_export(seeded, catalog, tmp_path):
    path = reports.to_excel(reports.tables(seeded, catalog), tmp_path / "out" / "r.xlsx",
                            None, datetime(2026, 12, 1, tzinfo=UTC))
    book = load_workbook(path)
    assert book.sheetnames[0] == "Notes"
    prices = book["Prices"]
    header = [c.value for c in prices[1]]
    ret_col = header.index("ret_1m") + 1
    assert prices.cell(2, ret_col).number_format == "0.0%"
    assert prices.cell(2, header.index("close") + 1).number_format == "#,##0.00"


def test_percent_columns():
    assert reports.is_percent("ret_1y") and reports.is_percent("vs_avg_pct")
    assert not reports.is_percent("vs_avg") and not reports.is_percent("close")


def test_terminal_format():
    frame = pd.DataFrame({"ret_1d": [0.0123, None], "vol_20d": [0.25, 0.3], "n": [3, 4],
                          "value": [1234.5, 2.0]})
    text = reports.for_terminal(frame)
    assert "+1.2%" in text and "25.0%" in text and "+25.0%" not in text
    assert "1,234.50" in text
    assert text.splitlines()[2].split()[:3] == ["1", "-", "30.0%"]  # NaN as a dash
    assert text.splitlines()[1].split()[3] == "3"                   # integers stay integers


@pytest.mark.parametrize("args", [["fundamentals"], ["prices"],
                                  ["fundamentals", "--as-of", "2024-06-30"]])
def test_cli_reports_run(db_file, capsys, args):
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert ("as of 2024-06-30" in out) == ("--as-of" in args)


def test_cli_export(db_file, tmp_path, capsys):
    out = tmp_path / "book.xlsx"
    assert cli.main(["export", "--out", str(out), "--as-of", "2025-12-31"]) == 0
    notes = load_workbook(out)["Notes"]
    assert notes["B2"].value == "2025-12-31"
