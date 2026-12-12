"""The storage forecast as tables for the terminal and an Excel workbook."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

from .. import workbook
from . import storage
from .storage import Forecast

LABELS = {
    "item": "Item", "value": "Value", "detail": "Detail",
    "week": "Week ending", "report_day": "Report due", "weather_days": "Days of weather known",
    "forecast": "Forecast change (bcf)", "actual": "Actual change (bcf)",
    "avg_5y_change": "Five-year average change (bcf)", "forecast_miss": "Forecast vs average",
    "actual_miss": "Actual vs average", "error": "Error (bcf)",
    "naive_error": "Five-year average error", "persistence_error": "Last week's miss error",
    "hdd_dev": "Heating degree days vs normal", "cdd_dev": "Cooling degree days vs normal",
    "miss_lag": "Last week's miss", "method": "Method", "season": "Season",
    "weeks": "Weeks", "mae": "Mean absolute error (bcf)", "rmse": "Root mean square error",
    "bias": "Bias (actual - forecast)", "vs_five_year": "Error cut vs five-year average",
    "year": "Year", "term": "Term", "coef": "Coefficient", "stderr": "Standard error",
    "t_stat": "t-statistic", "abs_error": "Size of error",
}
BCF = {"forecast", "actual", "avg_5y_change", "forecast_miss", "actual_miss", "error",
       "naive_error", "persistence_error", "miss_lag", "mae", "rmse", "bias", "abs_error",
       "hdd_dev", "cdd_dev"}
TERMS = {"const": "Intercept (bcf)", "hdd_dev": "Per heating degree day above normal",
         "cdd_dev": "Per cooling degree day above normal",
         "miss_lag": "Per bcf of last week's miss"}


def number_format(column: str) -> str | None:
    if column in BCF:
        return "#,##0.0"
    if column in {"vs_five_year"}:
        return "0%"
    if column in {"coef", "stderr", "t_stat"}:
        return "0.000"
    return None


def next_report(fc: Forecast) -> pd.DataFrame:
    n = fc.next_week
    if n is None:
        return pd.DataFrame([{"item": "Next report", "value": "No weather for it yet"}])
    rows = [
        ("Week ending", n["week"]), ("Report due (usual Thursday)", n["report_day"]),
        ("Days of weather known", f"{n['weather_days']} of 7"),
        ("Forecast change, bcf", round(n["forecast"], 1)),
        ("Five-year average change, bcf", round(n["avg_5y_change"], 1)),
        ("Weather effect, bcf", round(n["weather_effect"], 1)),
        ("Trend effect (intercept and last week's miss), bcf", round(n["trend_effect"], 1)),
        ("Heating degree days (normal)", f"{n['hdd']:.0f} ({n['hdd_normal']:.0f})"),
        ("Cooling degree days (normal)", f"{n['cdd']:.0f} ({n['cdd_normal']:.0f})"),
        ("Last report", f"{n['last_week']}: {n['last_actual']:+.0f} bcf"),
        ("Typical error, last two years, bcf", round(n["typical_error"], 1)),
    ]
    return pd.DataFrame(rows, columns=["item", "value"]).astype({"value": str})


def model(fc: Forecast) -> pd.DataFrame:
    m = fc.model
    terms = ["const", *storage.FEATURES]
    return pd.DataFrame({"term": [TERMS[t] for t in terms], "coef": m.coef,
                         "stderr": m.stderr, "t_stat": m.coef / m.stderr})


def by_year(history: pd.DataFrame) -> pd.DataFrame:
    g = history.groupby(history.index.year)
    return pd.DataFrame({"year": g.size().index, "weeks": g.size().to_numpy(),
                         "mae": g.error.apply(lambda e: e.abs().mean()).to_numpy(),
                         "naive_error": g.naive_error.apply(lambda e: e.abs().mean()).to_numpy(),
                         "bias": g.error.mean().to_numpy()})


def largest_misses(history: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    h = history.assign(abs_error=history.error.abs()).nlargest(n, "abs_error")
    return h.reset_index()[["week", "actual", "forecast", "avg_5y_change", "error",
                            "hdd_dev", "cdd_dev"]]


def history_table(history: pd.DataFrame) -> pd.DataFrame:
    out = history.reset_index()[["week", "actual", "forecast", "avg_5y_change", "error",
                                 "naive_error", "forecast_miss", "actual_miss", "hdd_dev",
                                 "cdd_dev", "miss_lag"]]
    out["week"] = out.week.dt.date
    return out.iloc[::-1].reset_index(drop=True)


def tables(fc: Forecast) -> dict[str, pd.DataFrame]:
    misses = largest_misses(fc.history)
    misses["week"] = misses.week.dt.date
    return {
        "Next report": next_report(fc),
        "Accuracy": storage.accuracy(fc.history),
        "By year": by_year(fc.history),
        "Model": model(fc),
        "Largest misses": misses,
        "Forecasts": history_table(fc.history),
    }


def notes(fc: Forecast, generated: datetime) -> pd.DataFrame:
    h = fc.history
    m = fc.model
    rows = [
        ("Data", "Real. Lower-48 working gas in storage from EIA's weekly report; daily "
         "population-weighted heating and cooling degree days for the contiguous US from "
         "NOAA's Climate Prediction Center. Values are the latest revisions."),
        ("Generated (UTC)", generated.isoformat(timespec="seconds")),
        ("Data as of", str(fc.as_of or "latest")),
        ("What is forecast", "The week's change in working gas, as the miss against the "
         "five-year average change for that week: the market's first guess."),
        ("Model", "Least squares of that miss on heating degree days against their "
         "five-year normal, cooling degree days against theirs, and last week's miss, with "
         "an intercept. Fitted on the five years of weeks before each forecast and refitted "
         "every week. Nothing in it was chosen from its results."),
        ("Timing", "Each forecast in the history is made the Wednesday before the report, "
         "with storage through the week before and degree days through the Friday, each "
         "day published two days later. A forecast made before Wednesday counts days not "
         "yet published at their normal."),
        ("Comparisons", "Five-year average: forecasting no miss. Last week's miss again: "
         "the five-year average plus last week's miss."),
        ("Window", f"{h.index[0].date()} to {h.index[-1].date()}, {len(h)} weeks. The first "
         "two years of stored history are needed to fit the first forecast."),
        ("Latest fit", f"{m.weeks} weeks, {m.first.date()} to {m.last.date()}, R-squared "
         f"{m.r2:.2f}."),
        ("Limits", "Weather is national, so a cold Northeast and a mild South can cancel. "
         "Supply shocks, such as wells freezing in Winter Storms Uri (February 2021) and "
         "Elliott (December 2022), are invisible to it, and so are EIA's occasional "
         "reclassifications between storage categories. Analysts' surveys use regional "
         "weather, pipeline flows and power burn, and are usually closer."),
    ]
    return pd.DataFrame(rows, columns=["item", "detail"])


def to_excel(sheets: dict[str, pd.DataFrame], notes_frame: pd.DataFrame,
             path: Path | BinaryIO) -> Path | BinaryIO:
    return workbook.write(sheets, notes_frame, path, LABELS, number_format)


def for_terminal(frame: pd.DataFrame) -> str:
    out = frame.astype(object).where(frame.notna(), "-")
    for column in frame.columns:
        fmt = number_format(str(column))
        if fmt and pd.api.types.is_numeric_dtype(frame[column]):
            spec = {"#,##0.0": ",.1f", "0%": ".0%", "0.000": ".3f"}[fmt]
            out[column] = frame[column].map(
                lambda v, s=spec: "-" if pd.isna(v) or np.isinf(v) else f"{v:{s}}")
    return out.rename(columns=lambda c: LABELS.get(c, c)).to_string(index=False)
