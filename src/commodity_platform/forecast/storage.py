"""A forecast of EIA's weekly gas storage change, from the week's weather.

The market's first guess at a storage report is the five-year average change for that
week. Weather moves gas demand most: cold weeks pull more from storage, hot weeks burn
more gas for power. So the model forecasts the miss against the five-year average from:

- heating degree days over the report week against their five-year normal,
- cooling degree days against theirs,
- last week's miss, which carries supply and demand trends the weather does not,

fitted by least squares on the five years of weeks before the one forecast, and refitted
every week. Nothing about the model was chosen from its results.

Timing: a report covers the week to Friday and is published the next Thursday. The
forecast is made on the Wednesday before, with storage through the previous week and
degree days through the Friday (each day published two days later). So every forecast
in the history could have been made at the time. Days not yet published, in a forecast
made earlier than Wednesday, count at their normal.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .. import fundamentals as fu
from .. import queries
from ..config import Catalog
from ..ingestion import weather

STORAGE = "NW2_EPG0_SWO_R48_BCF"
WEATHER_LAG_DAYS = 2           # a day's degree days are published two days later
FORECAST_DAYS_AFTER = 5        # forecasts are made the Wednesday after the week ends
WINDOW_WEEKS = 260             # five years of weeks to fit on
MIN_WEEKS = 104                # at least two years before the first forecast
FEATURES = ["hdd_dev", "cdd_dev", "miss_lag"]
WINTER = (11, 12, 1, 2, 3)     # EIA's withdrawal season, November to March


def weekly_degree_days(conn: sqlite3.Connection, as_of: date | None) -> pd.DataFrame:
    """Each report week's degree days (Saturday to Friday) and how many days are known."""
    cutoff = (as_of - timedelta(days=WEATHER_LAG_DAYS)).isoformat() if as_of else "9999"
    raw = pd.read_sql("SELECT series, day, value FROM degree_days WHERE day <= ?", conn,
                      params=(cutoff,), parse_dates=["day"])
    if raw.empty:
        raise ValueError("No degree days stored: run `cplat refresh`")
    daily = raw.pivot(index="day", columns="series", values="value")
    out = pd.DataFrame({
        "hdd": daily[weather.SERIES["HDD"]].resample("W-FRI").sum(),
        "cdd": daily[weather.SERIES["CDD"]].resample("W-FRI").sum(),
        "days": daily[weather.SERIES["HDD"]].resample("W-FRI").count(),
    })
    return out[out.days > 0]


def _with_normal(values: pd.Series, days: pd.Series) -> pd.DataFrame:
    """Weekly sums against their five-year normal. A partly published week is completed
    at its normal for the missing days; its normal does not depend on its own value."""
    complete = values[days == 7]
    partial = values[days < 7]
    normals = fu.seasonal(pd.concat([complete, partial]).sort_index(), "weekly").avg_5y
    estimate = values + (7 - days) / 7 * normals.reindex(values.index)
    filled = values.where(days == 7, estimate)
    return pd.DataFrame({"value": filled, "normal": normals.reindex(values.index)})


def _five_year_change(storage: pd.Series, through: pd.Timestamp) -> pd.Series:
    """The five-year average change for every week to `through`, including weeks not yet
    reported: the average uses earlier years only, so it is known in advance."""
    weeks = pd.date_range(storage.index[0], through, freq="W-FRI")
    extended = storage.reindex(weeks).ffill()   # placeholders never enter their own average
    table = fu.seasonal(extended, "weekly")
    return table.avg_5y_change


def weeks(conn: sqlite3.Connection, as_of: date | None = None) -> pd.DataFrame:
    """Every report week: the actual change if published, the five-year average change,
    the weather against normal, and last week's miss."""
    storage = queries.series(conn, STORAGE, as_of)
    if storage.empty:
        raise ValueError("No gas storage stored: run `cplat refresh`")
    wx = weekly_degree_days(conn, as_of)
    hdd = _with_normal(wx.hdd, wx.days)
    cdd = _with_normal(wx.cdd, wx.days)
    through = max(storage.index[-1], wx.index[-1])
    avg = _five_year_change(storage, through)
    f = pd.DataFrame(index=avg.index)
    f["published"] = f.index.isin(storage.index)
    gaps = storage.index.to_series().diff().dt.days
    f["change"] = storage.diff().where(gaps == 7).reindex(f.index)
    f["avg_5y_change"] = avg
    f["miss"] = f.change - f.avg_5y_change
    f["weather_days"] = wx.days.reindex(f.index)
    f["hdd"], f["hdd_normal"] = hdd.value, hdd.normal
    f["cdd"], f["cdd_normal"] = cdd.value, cdd.normal
    f["hdd_dev"] = f.hdd - f.hdd_normal
    f["cdd_dev"] = f.cdd - f.cdd_normal
    f["miss_lag"] = f.miss.shift(1)
    return f.dropna(subset=["avg_5y_change", "hdd_dev", "cdd_dev"])


@dataclass
class Fit:
    coef: np.ndarray            # intercept, then FEATURES
    stderr: np.ndarray
    r2: float
    weeks: int
    first: pd.Timestamp
    last: pd.Timestamp


def fit(train: pd.DataFrame) -> Fit:
    """Least squares of the miss on the features, with ordinary standard errors."""
    x = np.column_stack([np.ones(len(train)), train[FEATURES].to_numpy(float)])
    y = train.miss.to_numpy(float)
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    dof = max(len(y) - x.shape[1], 1)
    sigma2 = resid @ resid / dof
    stderr = np.sqrt(np.diag(sigma2 * np.linalg.pinv(x.T @ x)))
    total = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (resid @ resid) / total if total > 0 else np.nan
    return Fit(coef, stderr, r2, len(y), train.index[0], train.index[-1])


def training(frame: pd.DataFrame, week: pd.Timestamp) -> pd.DataFrame:
    """The weeks a forecast for `week` may learn from: published before it, at most five
    years back, with every feature known."""
    earlier = frame[(frame.index < week) & frame.published]
    earlier = earlier[earlier.index > week - pd.Timedelta(weeks=WINDOW_WEEKS)]
    return earlier.dropna(subset=["miss", *FEATURES])


def predict(model: Fit, row: pd.Series) -> float:
    return float(model.coef[0] + row[FEATURES].to_numpy(float) @ model.coef[1:])


def walk_forward(frame: pd.DataFrame) -> pd.DataFrame:
    """For every published week, the forecast made the Wednesday before it was reported."""
    rows = []
    for week, row in frame[frame.published].iterrows():
        train = training(frame, week)
        if len(train) < MIN_WEEKS or pd.isna(row.miss_lag) or pd.isna(row.change):
            continue
        model = fit(train)
        miss = predict(model, row)
        rows.append({
            "week": week, "actual": row.change, "avg_5y_change": row.avg_5y_change,
            "forecast": row.avg_5y_change + miss, "forecast_miss": miss,
            "actual_miss": row.miss, "hdd_dev": row.hdd_dev, "cdd_dev": row.cdd_dev,
            "miss_lag": row.miss_lag,
        })
    columns = ["week", "actual", "avg_5y_change", "forecast", "forecast_miss", "actual_miss",
               "hdd_dev", "cdd_dev", "miss_lag"]
    out = pd.DataFrame(rows, columns=columns).set_index("week")
    out.index = pd.DatetimeIndex(out.index, name="week")
    out["error"] = out.actual - out.forecast
    out["naive_error"] = out.actual - out.avg_5y_change
    out["persistence_error"] = out.actual - (out.avg_5y_change + out.miss_lag)
    return out


def report_day(week: pd.Timestamp) -> date:
    """EIA's usual release: the Thursday after the week ends (holidays move it)."""
    return (week + pd.Timedelta(days=6)).date()


@dataclass
class Forecast:
    as_of: date | None
    frame: pd.DataFrame          # weeks()
    history: pd.DataFrame        # walk_forward()
    next_week: dict | None       # the forecast for the next report, if any weather is in
    model: Fit                   # the fit behind it (or the latest one)


def run(conn: sqlite3.Connection, catalog: Catalog, as_of: date | None = None) -> Forecast:
    del catalog                  # the series is fixed; the argument keeps the usual shape
    frame = weeks(conn, as_of)
    history = walk_forward(frame)
    pending = frame[~frame.published]
    last = frame[frame.published].index[-1]
    week = last + pd.Timedelta(days=7)
    train = training(frame, week)
    if len(train) < MIN_WEEKS:
        raise ValueError(f"Only {len(train)} weeks to fit on, {MIN_WEEKS} needed: is enough "
                         "history stored? Run `cplat refresh`")
    model = fit(train)
    nxt = None
    if len(pending) and pending.index[0] == week and pd.notna(frame.loc[last, "miss"]):
        row = pending.iloc[0].copy()
        row["miss_lag"] = frame.loc[last, "miss"]
        miss = predict(model, row)
        recent = history[history.index > week - pd.Timedelta(weeks=104)]
        nxt = {
            "week": week.date(), "report_day": report_day(week),
            "weather_days": int(row.weather_days), "forecast": row.avg_5y_change + miss,
            "avg_5y_change": row.avg_5y_change, "forecast_miss": miss,
            "weather_effect": float(model.coef[1] * row.hdd_dev + model.coef[2] * row.cdd_dev),
            "trend_effect": float(model.coef[0] + model.coef[3] * row.miss_lag),
            "hdd": row.hdd, "hdd_normal": row.hdd_normal, "cdd": row.cdd,
            "cdd_normal": row.cdd_normal, "last_week": last.date(),
            "last_actual": frame.loc[last, "change"],
            "typical_error": float(recent.error.abs().mean()) if len(recent) else np.nan,
        }
    return Forecast(as_of, frame, history, nxt, model)


def accuracy(history: pd.DataFrame) -> pd.DataFrame:
    """The model against the five-year average and against last week's miss repeating."""
    rows = []
    for name, column in (("Model", "error"), ("Five-year average", "naive_error"),
                         ("Last week's miss again", "persistence_error")):
        for season, mask in (("All weeks", slice(None)),
                             ("Withdrawal (Nov-Mar)", history.index.month.isin(WINTER)),
                             ("Injection (Apr-Oct)", ~history.index.month.isin(WINTER))):
            e = history.loc[mask, column]
            rows.append({"method": name, "season": season, "weeks": len(e),
                         "mae": e.abs().mean(), "rmse": float(np.sqrt((e ** 2).mean())),
                         "bias": e.mean()})
    out = pd.DataFrame(rows)
    naive = out[out.method == "Five-year average"].set_index("season").mae
    out["vs_five_year"] = 1 - out.mae / out.season.map(naive)
    return out


def direction(history: pd.DataFrame) -> float:
    """How often the model calls the side of the five-year average the report lands on."""
    called = np.sign(history.forecast_miss) == np.sign(history.actual_miss)
    return float(called.mean())
