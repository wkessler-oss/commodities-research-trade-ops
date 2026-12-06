"""Altair charts for the dashboard.

Each instrument keeps one colour on every chart, whatever is selected. Every chart has a
hover readout. Charts take wide frames indexed by date.
"""

from __future__ import annotations

import altair as alt
import pandas as pd

# Categorical slots in a fixed, colour-vision-checked order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MUTED = "#8a8a8a"
BAND = "#9dc8f7"
NEGATIVE, NEUTRAL, POSITIVE = "#ec4647", "#efefef", "#257de0"
HEIGHT = 300
DATE_AXIS = alt.Axis(format="%b %Y", labelOverlap=True, title=None)
LEGEND = alt.Legend(orient="top", labelLimit=400)
SPREAD_SCALE = alt.Scale(domain=["Spread", "1-year average"], range=[SERIES[0], MUTED])


def symbol_scale(all_symbols: list[str], shown: list[str]) -> alt.Scale:
    """Only the shown symbols, each in the colour its catalog position gives it."""
    colours = dict(zip(all_symbols, SERIES, strict=False))
    return alt.Scale(domain=shown, range=[colours[s] for s in shown])


def named_scale(names: list[str]) -> alt.Scale:
    """Categorical slots in order, for charts whose series are measures, not instruments."""
    return alt.Scale(domain=names, range=SERIES[: len(names)])


def _long(wide: pd.DataFrame, value: str) -> pd.DataFrame:
    frame = wide.rename_axis("date").reset_index()
    return frame.melt("date", var_name="series", value_name=value).dropna()


def _crosshair(wide: pd.DataFrame, fmt: str) -> list[alt.Chart]:
    """A vertical rule at the nearest date, with every series' value in the tooltip."""
    frame = wide.rename_axis("date").reset_index()
    frame.columns = [str(c) for c in frame.columns]
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["date"], empty=False)
    tooltip = [alt.Tooltip("date:T", title="Date")] + [
        alt.Tooltip(f"{c}:Q", format=fmt, title=c) for c in frame.columns[1:]
    ]
    rule = alt.Chart(frame).mark_rule(color=MUTED, strokeWidth=1).encode(
        x="date:T",
        opacity=alt.condition(nearest, alt.value(0.7), alt.value(0)),
        tooltip=tooltip,
    ).add_params(nearest)
    return [rule]


def lines(
    wide: pd.DataFrame, title: str, fmt: str, scale: alt.Scale | None = None,
    zero: bool = False, axis_fmt: str | None = None,
) -> alt.LayerChart:
    """One line per column, coloured by a fixed scale so colours follow the entity."""
    long = _long(wide, "value")
    color = alt.Color("series:N", title=None, scale=scale or alt.Undefined, legend=LEGEND)
    line = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("date:T", axis=DATE_AXIS),
        y=alt.Y("value:Q", title=title, scale=alt.Scale(zero=zero),
                axis=alt.Axis(format=axis_fmt or fmt)),
        color=color,
    )
    return alt.layer(line, *_crosshair(wide, fmt)).properties(height=HEIGHT)


def seasonal(frame: pd.DataFrame, unit: str, name: str) -> alt.LayerChart:
    """Value against the shaded five-year min-max range and the dashed five-year average."""
    data = frame[["value", "avg_5y", "min_5y", "max_5y"]].rename_axis("date").reset_index()
    base = alt.Chart(data).encode(x=alt.X("date:T", axis=DATE_AXIS))
    band = base.mark_area(color=BAND, opacity=0.35).encode(
        y=alt.Y("min_5y:Q", title=unit, scale=alt.Scale(zero=False)), y2="max_5y:Q",
    )
    long = data.melt("date", ["value", "avg_5y"], var_name="measure", value_name="v").dropna()
    long["measure"] = long.measure.map({"value": name, "avg_5y": "Five-year average"})
    line = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x="date:T",
        y=alt.Y("v:Q", title=unit, scale=alt.Scale(zero=False)),
        color=alt.Color("measure:N", title=None, legend=LEGEND,
                        scale=alt.Scale(domain=[name, "Five-year average"],
                                        range=[SERIES[0], MUTED])),
        strokeDash=alt.StrokeDash(
            "measure:N", legend=None,
            scale=alt.Scale(domain=[name, "Five-year average"], range=[[1, 0], [5, 4]])),
    )
    hover = frame[["value", "avg_5y", "min_5y", "max_5y"]].rename(columns={
        "value": "Value", "avg_5y": "Five-year avg", "min_5y": "Five-year min",
        "max_5y": "Five-year max"})
    return alt.layer(band, line, *_crosshair(hover, ",.1f")).properties(height=HEIGHT)


def correlation(matrix: pd.DataFrame) -> alt.LayerChart:
    """Diverging red-grey-blue heatmap, fixed to [-1, 1] so colour means the same each day."""
    order = list(matrix.columns)
    data = matrix.rename_axis("row").reset_index().melt("row", var_name="col", value_name="r")
    base = alt.Chart(data).encode(
        x=alt.X("col:N", sort=order, title=None, axis=alt.Axis(orient="top", labelAngle=0)),
        y=alt.Y("row:N", sort=order, title=None),
    )
    cells = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("r:Q", title="Correlation",
                        scale=alt.Scale(domain=[-1, 0, 1], range=[NEGATIVE, NEUTRAL, POSITIVE])),
        tooltip=[alt.Tooltip("row:N", title="Row"), alt.Tooltip("col:N", title="Column"),
                 alt.Tooltip("r:Q", format=".2f", title="Correlation")],
    )
    text = base.mark_text(fontSize=12).encode(
        text=alt.Text("r:Q", format=".2f"),
        # Light text on the saturated ends of the scale, dark text near zero.
        color=alt.condition("abs(datum.r) > 0.6", alt.value("white"), alt.value("#191919")),
    )
    return alt.layer(cells, text).properties(height=HEIGHT)


def bars_with_limits(series: pd.Series, title: str, limit: float) -> alt.LayerChart:
    """Bars around zero with dashed lines at +/- limit, for a reconciliation difference."""
    data = series.rename("v").rename_axis("date").reset_index().dropna()
    bars = alt.Chart(data).mark_bar(color=SERIES[0]).encode(
        x=alt.X("date:T", axis=DATE_AXIS),
        y=alt.Y("v:Q", title=title),
        tooltip=[alt.Tooltip("date:T", title="Week"), alt.Tooltip("v:Q", format="+.2f",
                                                                  title=title)],
    )
    rules = alt.Chart(pd.DataFrame({"y": [-limit, limit]})).mark_rule(
        color=NEGATIVE, strokeDash=[5, 4]).encode(y="y:Q")
    return alt.layer(bars, rules).properties(height=HEIGHT)


def stacked_bars(wide: pd.DataFrame, title: str, fmt: str, scale: alt.Scale,
                 axis_fmt: str | None = None) -> alt.Chart:
    """One bar per row (a week), stacked by column, coloured by a fixed scale."""
    long = _long(wide, "value")
    long = long[long.value != 0]
    return alt.Chart(long).mark_bar(stroke="white", strokeWidth=1).encode(
        x=alt.X("date:O", timeUnit="yearmonthdate", title=None,
                axis=alt.Axis(format="%d %b", labelAngle=0, labelOverlap=True)),
        y=alt.Y("sum(value):Q", title=title, axis=alt.Axis(format=axis_fmt or fmt)),
        color=alt.Color("series:N", title=None, scale=scale, legend=LEGEND),
        order=alt.Order("series:N"),
        tooltip=[alt.Tooltip("date:T", title="Week ending", format="%d %b %Y"),
                 alt.Tooltip("series:N", title="Instrument"),
                 alt.Tooltip("value:Q", format=fmt, title=title)],
    ).properties(height=HEIGHT)


def category_bars(counts: pd.DataFrame, scale: alt.Scale) -> alt.Chart:
    """Horizontal bars per category, biggest first, stacked by source."""
    order = counts.drop_duplicates("label").label.tolist()
    return alt.Chart(counts).mark_bar(stroke="white", strokeWidth=1).encode(
        y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X("raised:Q", title="Breaks raised", axis=alt.Axis(tickMinStep=1)),
        color=alt.Color("source:N", title=None, scale=scale, legend=LEGEND),
        tooltip=[alt.Tooltip("label:N", title="Category"),
                 alt.Tooltip("source:N", title="Source"),
                 alt.Tooltip("raised:Q", title="Raised")],
    ).properties(height=alt.Step(24))
