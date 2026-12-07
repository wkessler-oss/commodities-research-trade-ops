"""Formatted Excel workbooks for the operations reports: a notes sheet first, then one
sheet per table with readable headers, number formats, filters and frozen headers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HEADER = PatternFill("solid", fgColor="E2E8F0")
SHADE = PatternFill("solid", fgColor="FDE2E1")


def write(sheets: dict[str, pd.DataFrame], notes: pd.DataFrame, path: Path | BinaryIO,
          labels: dict[str, str], number_format: Callable[[str], str | None],
          shade: Callable[[pd.DataFrame], np.ndarray | None] | None = None
          ) -> Path | BinaryIO:
    """Write to a file, or to a buffer (for a download).

    notes: two columns, item and detail; its first row is shown in bold red.
    number_format: the Excel format for a column name, or None for the default.
    shade: rows of a sheet to highlight, or None.
    """
    if isinstance(path, Path):
        path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        notes.rename(columns=str.title).to_excel(writer, sheet_name="Notes", index=False)
        sheet = writer.sheets["Notes"]
        sheet.column_dimensions["A"].width = 34
        sheet.column_dimensions["B"].width = 110
        for row in sheet.iter_rows(min_row=2):
            row[1].alignment = Alignment(wrap_text=True, vertical="top")
            row[0].alignment = Alignment(vertical="top")
        sheet["A2"].font = sheet["B2"].font = Font(bold=True, color="B42318")
        _header(sheet)
        for name, frame in sheets.items():
            frame.rename(columns=lambda c: labels.get(c, c)).to_excel(
                writer, sheet_name=name, index=False)
            _format(writer.sheets[name], frame, labels, number_format)
            rows = shade(frame) if shade else None
            if rows is not None:
                for row_number in np.flatnonzero(rows) + 2:
                    for cell in writer.sheets[name][int(row_number)]:
                        cell.fill = SHADE
    return path


def _header(sheet) -> None:
    for cell in sheet[1]:
        cell.font, cell.fill = Font(bold=True), HEADER
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    sheet.freeze_panes = "A2"


def _format(sheet, frame: pd.DataFrame, labels: dict[str, str],
            number_format: Callable[[str], str | None]) -> None:
    _header(sheet)
    if len(frame):
        sheet.auto_filter.ref = sheet.dimensions
    for i, column in enumerate(frame.columns, start=1):
        letter = get_column_letter(i)
        # Room for the longest value, and for the header on at most two lines.
        label = len(labels.get(column, str(column)))
        shown = frame[column].head(500).map(
            lambda v: f"{v:,.2f}" if isinstance(v, float) else str(v))
        values = [len(text) for text in shown]
        longest = max([label if label <= 16 else (label + 1) // 2, *values])
        sheet.column_dimensions[letter].width = max(9, min(40, round(longest * 1.1) + 2))
        fmt = number_format(str(column))
        if fmt:
            for cell in sheet[letter][1:]:
                cell.number_format = fmt
