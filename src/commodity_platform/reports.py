"""Research tables for the terminal and an Excel workbook."""

from __future__ import annotations

import sqlite3
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from openpyxl.utils import get_column_letter

from . import fundamentals as fu
from . import prices, queries
from .config import Catalog

PERCENT_PREFIXES = ("ret_", "vol_", "max_drawdown", "pct_of")
PERCENT_SUFFIXES = ("_pct",)
SIGNED_PREFIXES = ("ret_", "vs_", "max_drawdown")

NOTES = [
    ("Market and fundamental data", "Real. US Energy Information Administration and Yahoo "
     "Finance."),
    ("Futures returns", "Sessions whose return spans a contract roll, or a non-positive "
     "price, are dropped and count as zero in compounded returns."),
    ("Five-year range", "The same calendar date in each of the previous five years, "
     "interpolated between weekly reports. Current year excluded."),
    ("Crude balance", "kbbl/d. 'unaccounted' is computed here and compared with EIA's "
     "published figure; the platform's check fails if recent weeks differ by over 5 kb/d."),
    ("Gas balance", "bcf/d. The residual is not reconciled to a published figure."),
    ("Brent-WTI spread", "EIA spot prices, which compare the same delivery timing."),
]


def is_percent(column: str) -> bool:
    return column.startswith(PERCENT_PREFIXES) or column.endswith(PERCENT_SUFFIXES)


def tables(
    conn: sqlite3.Connection, catalog: Catalog, as_of: date | None = None
) -> dict[str, pd.DataFrame]:
    """Every research table, keyed by sheet name. Each respects `as_of`."""
    meta = {s.series_id: s for s in catalog.series}

    def seasonal_history(sid: str) -> pd.DataFrame:
        s = meta[sid]
        divisor, unit, _ = fu.display_unit(s.unit, s.category, s.frequency)
        frame = fu.seasonal(queries.series(conn, sid, as_of) / divisor, s.frequency)
        return frame.rename(columns=lambda c: f"{c} ({unit})" if not is_percent(c) else c)

    returns = prices.returns_frame(conn, catalog, as_of)
    return {
        "Weekly snapshot": fu.snapshot(conn, catalog, fu.WEEKLY_SNAPSHOT, as_of),
        "Monthly snapshot": fu.snapshot(conn, catalog, fu.MONTHLY_SNAPSHOT, as_of),
        "Crude balance": fu.crude_balance(conn, as_of),
        "Gas balance": fu.gas_balance(conn, as_of),
        "Crude stocks vs 5y": seasonal_history("WCESTUS1"),
        "Gas storage vs 5y": seasonal_history("NW2_EPG0_SWO_R48_BCF"),
        "Prices": prices.summary(conn, catalog, as_of),
        "Correlation 1y": prices.correlation(returns),
        "Brent-WTI spread": prices.brent_wti_spread(conn, as_of),
    }


def to_excel(
    sheets: dict[str, pd.DataFrame], path: Path, as_of: date | None, generated: datetime
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    notes = pd.DataFrame(
        [("Data as of", str(as_of or "latest")), ("Generated (UTC)", generated.isoformat()),
         *NOTES],
        columns=["item", "detail"],
    )
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        notes.to_excel(writer, sheet_name="Notes", index=False)
        writer.sheets["Notes"].column_dimensions["A"].width = 28
        writer.sheets["Notes"].column_dimensions["B"].width = 110
        for name, frame in sheets.items():
            out = frame.copy()
            if isinstance(out.index, pd.DatetimeIndex):
                out.index = out.index.date
            out.to_excel(writer, sheet_name=name, index_label=frame.index.name or "")
            _format(writer.sheets[name], out)
    return path


def _format(sheet, frame: pd.DataFrame) -> None:
    sheet.freeze_panes = "B2"
    columns = [frame.index.name or "", *map(str, frame.columns)]
    for i, column in enumerate(columns, start=1):
        letter = get_column_letter(i)
        sheet.column_dimensions[letter].width = max(12, min(40, len(column) + 2))
        if i == 1:
            continue
        number_format = "0.0%" if is_percent(column) else "#,##0.00"
        for cell in sheet[letter][1:]:
            if isinstance(cell.value, float | int):
                cell.number_format = number_format


def for_terminal(frame: pd.DataFrame, digits: int = 2, transpose: bool = False) -> str:
    """Percent columns as percentages, other numbers rounded, NaN as a dash."""
    out = frame.copy()
    for column in out.columns:
        if not pd.api.types.is_numeric_dtype(out[column]):
            continue
        if is_percent(str(column)):
            sign = "+" if str(column).startswith(SIGNED_PREFIXES) else ""
            out[column] = out[column].map(lambda v, s=sign: "-" if pd.isna(v) else f"{v:{s}.1%}")
        elif pd.api.types.is_integer_dtype(out[column]):
            out[column] = out[column].map(lambda v: f"{v:,d}")
        else:
            out[column] = out[column].map(lambda v: "-" if pd.isna(v) else f"{v:,.{digits}f}")
    return (out.T if transpose else out).to_string()
