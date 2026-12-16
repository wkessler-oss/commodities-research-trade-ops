"""Altair charts for the dashboard.

Each instrument keeps one colour on every chart, whatever is selected. Every chart has a
hover readout. Charts take wide frames indexed by date.
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

# Categorical slots in a fixed, colour-vision-checked order. The seventh (purple) is at
# least 20 OKLab units from its neighbour under each simulated colour-vision deficiency.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#9b59b6"]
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


def with_benchmark(names: list[str], benchmark: str) -> alt.Scale:
    """Categorical slots in order, with the benchmark in grey."""
    others = [n for n in names if n != benchmark]
    return alt.Scale(domain=[*others, benchmark], range=[*SERIES[: len(others)], MUTED])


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
    zero: bool = False, axis_fmt: str | None = None, date_fmt: str | None = None,
) -> alt.LayerChart:
    """One line per column, coloured by a fixed scale so colours follow the entity.
    date_fmt: the date axis's format, for a window of days rather than months."""
    long = _long(wide, "value")
    color = alt.Color("series:N", title=None, scale=scale or alt.Undefined, legend=LEGEND)
    axis = DATE_AXIS if date_fmt is None else alt.Axis(format=date_fmt, labelOverlap=True,
                                                       title=None)
    line = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("date:T", axis=axis),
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


def _zero_rule() -> alt.Chart:
    return alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=MUTED).encode(x="z:Q")


def grouped_bars(long: pd.DataFrame, order: list[str], scale: alt.Scale,
                 title: str) -> alt.LayerChart:
    """Horizontal bars per group, one per benchmark, around zero."""
    bars = alt.Chart(long).mark_bar(stroke="white", strokeWidth=1).encode(
        y=alt.Y("group:N", sort=order, title=None, axis=alt.Axis(labelLimit=200)),
        yOffset=alt.YOffset("benchmark:N", sort=scale.domain),
        x=alt.X("bps:Q", title=title),
        color=alt.Color("benchmark:N", title=None, scale=scale, legend=LEGEND),
        tooltip=[alt.Tooltip("group:N", title="Group"),
                 alt.Tooltip("benchmark:N", title="Benchmark"),
                 alt.Tooltip("bps:Q", format="+.1f", title="bps")],
    )
    return alt.layer(bars, _zero_rule()).properties(height=alt.Step(14))


def cost_scatter(frame: pd.DataFrame, scale: alt.Scale) -> alt.LayerChart:
    """Each filled order: its cost against interval VWAP by its size against ADV, log
    scale. Outliers carry a dark ring."""
    base = alt.Chart(frame).encode(
        x=alt.X("pct_adv:Q", title="Order size, share of 20-day ADV",
                scale=alt.Scale(type="log"),
                axis=alt.Axis(format=".3~%", values=[1e-5, 1e-4, 1e-3, 1e-2, 1e-1])),
        y=alt.Y("interval_vwap_bps:Q", title="Cost vs interval VWAP, bps"),
        tooltip=[alt.Tooltip("order_id:N", title="Order"),
                 alt.Tooltip("symbol:N", title="Instrument"),
                 alt.Tooltip("side:N", title="Side"),
                 alt.Tooltip("order_type:N", title="Type"),
                 alt.Tooltip("interval_vwap_bps:Q", format="+.1f", title="vs interval VWAP"),
                 alt.Tooltip("pct_adv:Q", format=".2%", title="Order / ADV"),
                 alt.Tooltip("participation:Q", format=".2%", title="Participation"),
                 alt.Tooltip("notional:Q", format="$,.0f", title="Filled notional"),
                 alt.Tooltip("outlier:N", title="Outlier")],
    )
    points = base.mark_circle(size=64, opacity=0.8, stroke="white", strokeWidth=1).encode(
        color=alt.Color("symbol:N", title=None, scale=scale, legend=LEGEND))
    rings = base.transform_filter("datum.outlier").mark_circle(
        size=200, fill=None, stroke="#191919", strokeWidth=1.5)
    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=MUTED).encode(y="z:Q")
    return alt.layer(zero, points, rings).properties(height=HEIGHT)


def profile(frame: pd.DataFrame, scale: alt.Scale) -> alt.LayerChart:
    """Share of volume by hour of the session, one line per instrument."""
    long = frame.reset_index().melt("hour", var_name="series", value_name="share").dropna()
    base = alt.Chart(long).encode(
        x=alt.X("hour:O", title="Hour starting, exchange local time",
                axis=alt.Axis(labelAngle=0)),
        y=alt.Y("share:Q", title="Share of the day's volume", axis=alt.Axis(format=".0%")),
        color=alt.Color("series:N", title=None, scale=scale, legend=LEGEND),
    )
    line = base.mark_line(strokeWidth=2)
    dots = base.mark_circle(size=64, stroke="white", strokeWidth=1).encode(
        tooltip=[alt.Tooltip("series:N", title="Instrument"),
                 alt.Tooltip("hour:O", title="Hour"),
                 alt.Tooltip("share:Q", format=".1%", title="Share of volume")])
    return alt.layer(line, dots).properties(height=HEIGHT)


def order_day(day) -> alt.LayerChart:
    """An order's day, in exchange local time: each hourly bar's high-low range, the fills
    (black dots), and the prices the order is judged against. Its working hours are
    shaded. `day` is a tca_view.OrderDay."""
    bars = day.bars.assign(mid=day.bars.start + (day.bars.end - day.bars.start) / 2)
    scale = named_scale(day.levels.level.tolist())
    x_axis = alt.X("t:T", title=None, axis=alt.Axis(format="%H:%M", labelAngle=0))
    window = alt.Chart(pd.DataFrame({"t": [day.start], "t2": [max(day.end, day.start)]})
                       ).mark_rect(color=BAND, opacity=0.35).encode(x=x_axis, x2="t2:T")
    ranges = alt.Chart(bars.rename(columns={"mid": "t"})).mark_rule(
        color=MUTED, strokeWidth=6).encode(
        x="t:T", y=alt.Y("low:Q", title="Price", scale=alt.Scale(zero=False)), y2="high:Q",
        tooltip=[alt.Tooltip("start:T", format="%H:%M", title="Bar from"),
                 alt.Tooltip("high:Q", format=",.4f", title="High"),
                 alt.Tooltip("low:Q", format=",.4f", title="Low"),
                 alt.Tooltip("close:Q", format=",.4f", title="Close"),
                 alt.Tooltip("volume:Q", format=",.0f", title="Volume")])
    rules = alt.Chart(day.levels).mark_rule(strokeWidth=2, strokeDash=[5, 4]).encode(
        y="price:Q", color=alt.Color("level:N", title=None, scale=scale, legend=LEGEND),
        tooltip=[alt.Tooltip("level:N", title="Level"),
                 alt.Tooltip("price:Q", format=",.4f", title="Price")])
    dots = alt.Chart(day.fills.rename(columns={"at": "t"})).mark_circle(
        size=90, color="#191919", stroke="white", strokeWidth=1.5, opacity=1).encode(
        x="t:T", y="price:Q",
        tooltip=[alt.Tooltip("exec_id:N", title="Fill"),
                 alt.Tooltip("t:T", format="%H:%M:%S", title="At"),
                 alt.Tooltip("quantity:Q", format=",.0f", title="Quantity"),
                 alt.Tooltip("price:Q", format=",.4f", title="Price")])
    return alt.layer(window, ranges, rules, dots).properties(height=HEIGHT)


def lines_with_limit(wide: pd.DataFrame, title: str, fmt: str, scale: alt.Scale,
                     limit: float, warn: float, date_fmt: str | None = None) -> alt.LayerChart:
    """Lines against dashed rules at a limit (red) and its warning level (grey)."""
    rules = alt.Chart(pd.DataFrame({"value": [warn, limit], "line": ["Warn", "Limit"]})
                      ).mark_rule(strokeDash=[5, 4], strokeWidth=1.5).encode(
        y="value:Q",
        color=alt.Color("line:N", legend=None,
                        scale=alt.Scale(domain=["Warn", "Limit"], range=[MUTED, NEGATIVE])),
        tooltip=[alt.Tooltip("line:N", title="Line"),
                 alt.Tooltip("value:Q", format=fmt, title=title)])
    chart = lines(wide, title, fmt, scale, zero=True, axis_fmt="$,.2s", date_fmt=date_fmt)
    return alt.layer(chart, rules).resolve_scale(color="independent")


def backtest(frame: pd.DataFrame) -> alt.LayerChart:
    """Daily P&L on held positions as bars, the previous close's VaR as a loss line below
    zero, and the days the loss went beyond it in red."""
    data = frame.rename_axis("date").reset_index().assign(
        neg_var=lambda f: -f["var"],
        kind=lambda f: f.exception.map({True: "Loss beyond VaR", False: "Daily P&L"}))
    kinds = alt.Scale(domain=["Daily P&L", "Loss beyond VaR", "VaR 99% (previous close)"],
                      range=[SERIES[0], NEGATIVE, MUTED])
    tooltip = [alt.Tooltip("date:T", title="Date"),
               alt.Tooltip("pnl:Q", format="$,.0f", title="P&L on held positions"),
               alt.Tooltip("var:Q", format="$,.0f", title="VaR at the previous close")]
    bars = alt.Chart(data).mark_bar().encode(
        x=alt.X("date:T", axis=alt.Axis(format="%b %Y", tickCount="month", title=None)),
        y=alt.Y("pnl:Q", title="USD", axis=alt.Axis(format="$,.2s")),
        color=alt.Color("kind:N", title=None, scale=kinds, legend=LEGEND),
        tooltip=tooltip)
    line = alt.Chart(data.assign(kind="VaR 99% (previous close)")).mark_line(
        strokeWidth=2, interpolate="step-after").encode(
        x="date:T", y="neg_var:Q", color=alt.Color("kind:N", scale=kinds), tooltip=tooltip)
    return alt.layer(bars, line).properties(height=HEIGHT)


def exposure_bars(frame: pd.DataFrame, scale: alt.Scale) -> alt.LayerChart:
    """Net market value per instrument at a close: long to the right, short to the left."""
    order = frame.symbol.tolist()
    bars = alt.Chart(frame).mark_bar().encode(
        y=alt.Y("symbol:N", sort=order, title=None),
        x=alt.X("net_value:Q", title="Net market value, USD", axis=alt.Axis(format="$,.2s")),
        color=alt.Color("symbol:N", scale=scale, legend=None),
        tooltip=[alt.Tooltip("symbol:N", title="Instrument"),
                 alt.Tooltip("net_quantity:Q", format=",.0f", title="Net quantity"),
                 alt.Tooltip("net_value:Q", format="$,.0f", title="Net value"),
                 alt.Tooltip("gross_value:Q", format="$,.0f", title="Gross value"),
                 alt.Tooltip("net_use:Q", format=".0%", title="Use of net limit")])
    return alt.layer(bars, _zero_rule()).properties(height=alt.Step(28))


def pnl_bars(frame: pd.DataFrame, scale: alt.Scale, title: str) -> alt.LayerChart:
    """P&L per instrument: gains to the right, losses to the left."""
    order = frame.symbol.tolist()
    bars = alt.Chart(frame).mark_bar().encode(
        y=alt.Y("symbol:N", sort=order, title=None),
        x=alt.X("pnl:Q", title=title, axis=alt.Axis(format="$,.2s")),
        color=alt.Color("symbol:N", scale=scale, legend=None),
        tooltip=[alt.Tooltip("symbol:N", title="Instrument"),
                 alt.Tooltip("pnl:Q", format="$,.0f", title=title)])
    return alt.layer(bars, _zero_rule()).properties(height=alt.Step(28))


def price_curve(wide: pd.DataFrame, marks: pd.DataFrame, x_title: str, y_title: str,
                fmt: str = "$,.2f", x_fmt: str = "$,.2f") -> alt.LayerChart:
    """Lines against a benchmark price (not a date), with labelled vertical markers."""
    long = wide.reset_index().melt("price", var_name="series", value_name="value")
    names = list(wide.columns)
    base = alt.Chart(long).encode(
        x=alt.X("price:Q", title=x_title, axis=alt.Axis(format=x_fmt)),
        y=alt.Y("value:Q", title=y_title, axis=alt.Axis(format=fmt)),
        color=alt.Color("series:N", title=None, scale=named_scale(names), legend=LEGEND),
        tooltip=[alt.Tooltip("price:Q", format=x_fmt, title=x_title),
                 alt.Tooltip("series:N", title="Measure"),
                 alt.Tooltip("value:Q", format=fmt, title=y_title)])
    lines = base.mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=30))
    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=MUTED).encode(y="z:Q")
    layers = [zero, lines]
    if len(marks):
        rules = alt.Chart(marks).mark_rule(color=MUTED, strokeDash=[5, 4]).encode(
            x="price:Q", tooltip=[alt.Tooltip("marker:N", title="Marker"),
                                  alt.Tooltip("price:Q", format=x_fmt, title=x_title)])
        # One line of label per marker, stacked from the top, so close markers stay legible.
        stacked = marks.reset_index(drop=True).assign(
            row=lambda f: 10 + 14 * f.index.to_numpy())
        labels = alt.Chart(stacked).mark_text(align="left", dx=4, fontSize=11,
                                              color="#4a4a4a").encode(
            x="price:Q", y=alt.Y("row:Q", scale=None, axis=None), text="marker:N")
        layers += [rules, labels]
    return alt.layer(*layers).properties(height=HEIGHT)


def _event_rule(day, label: str) -> list[alt.Chart]:
    frame = pd.DataFrame({"date": [pd.Timestamp(day)], "label": [label]})
    rule = alt.Chart(frame).mark_rule(color=MUTED, strokeDash=[5, 4]).encode(
        x="date:T", tooltip=[alt.Tooltip("label:N", title="Marker"),
                             alt.Tooltip("date:T", title="Date", format="%d %b %Y")])
    text = alt.Chart(frame).mark_text(align="left", dx=4, dy=-4, fontSize=11,
                                      color="#4a4a4a").encode(
        x="date:T", y=alt.value(10), text="label:N")
    return [rule, text]


def term_structure(frame: pd.DataFrame, earnings_day, earnings_label: str) -> alt.LayerChart:
    """At-the-money vol by expiry, a bar from the bid vol to the ask vol, coloured by
    whether the expiry includes the next earnings."""
    names = ["Before next earnings", "Includes next earnings"]
    scale = named_scale(names)
    base = alt.Chart(frame).encode(
        x=alt.X("expiry:T", title="Expiry", axis=alt.Axis(format="%b %Y", labelOverlap=True)),
        color=alt.Color("spans:N", title=None, scale=scale,
                        legend=alt.Legend(orient="top", labelLimit=400, symbolOpacity=1)))
    tooltip = [alt.Tooltip("expiry:T", title="Expiry", format="%d %b %Y"),
               alt.Tooltip("days:Q", title="Days"),
               alt.Tooltip("atm:Q", title="ATM vol", format=".1%"),
               alt.Tooltip("atm_bid:Q", title="At the bid", format=".1%"),
               alt.Tooltip("atm_ask:Q", title="At the ask", format=".1%")]
    spread = base.mark_rule(strokeWidth=2, opacity=0.35).encode(
        y=alt.Y("atm_bid:Q", title="Implied volatility", axis=alt.Axis(format=".0%"),
                scale=alt.Scale(zero=False)), y2="atm_ask:Q", tooltip=tooltip)
    line = base.mark_line(strokeWidth=1.5).encode(y="atm:Q", color=alt.value(MUTED))
    dots = base.mark_point(size=80, filled=True, opacity=1).encode(y="atm:Q", tooltip=tooltip)
    layers = [spread, line, dots]
    if earnings_day is not None:
        layers += _event_rule(earnings_day, earnings_label)
    return alt.layer(*layers).properties(height=HEIGHT)


def smile(frame: pd.DataFrame) -> alt.LayerChart:
    """Quoted vols (midpoints, with bid-ask bars) and the fitted smile, by strike over
    forward, for the expiries either side of earnings."""
    names = list(dict.fromkeys(frame.expiry))
    scale = named_scale(names)
    base = alt.Chart(frame).encode(
        x=alt.X("moneyness:Q", title="Strike / forward", axis=alt.Axis(format=".0%"),
                scale=alt.Scale(zero=False)),
        color=alt.Color("expiry:N", title=None, scale=scale,
                        legend=alt.Legend(orient="top", labelLimit=400, symbolOpacity=1)))
    tooltip = [alt.Tooltip("expiry:N", title="Expiry"),
               alt.Tooltip("strike:Q", title="Strike", format=",.2f"),
               alt.Tooltip("moneyness:Q", title="Strike / forward", format=".1%"),
               alt.Tooltip("mid_vol:Q", title="Vol at mid", format=".1%"),
               alt.Tooltip("bid_vol:Q", title="At the bid", format=".1%"),
               alt.Tooltip("ask_vol:Q", title="At the ask", format=".1%")]
    spread = base.mark_rule(strokeWidth=2, opacity=0.3).encode(
        y=alt.Y("bid_vol:Q", title="Implied volatility", axis=alt.Axis(format=".0%"),
                scale=alt.Scale(zero=False)), y2="ask_vol:Q", tooltip=tooltip)
    dots = base.mark_point(size=50, filled=True).encode(y="mid_vol:Q", tooltip=tooltip)
    fit = base.mark_line(strokeWidth=2).encode(y="fitted_vol:Q")
    return alt.layer(spread, fit, dots).properties(height=HEIGHT)


def earnings_moves(frame: pd.DataFrame, implied: float) -> alt.LayerChart:
    """The share move on each past earnings day, with dashed lines at plus and minus the
    move the options imply for the next one."""
    order = frame.day.tolist()
    data = frame.assign(direction=np.where(frame.move >= 0, "Up", "Down"))
    bars = alt.Chart(data).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("day:N", sort=order, title=None, axis=alt.Axis(labelAngle=-45)),
        y=alt.Y("move:Q", title="Move on the earnings day", axis=alt.Axis(format="+.0%")),
        color=alt.Color("direction:N", title=None, legend=LEGEND, scale=alt.Scale(
            domain=["Up", "Down"], range=[POSITIVE, NEGATIVE])),
        tooltip=[alt.Tooltip("day:N", title="Earnings"),
                 alt.Tooltip("move:Q", title="Move", format="+.1%"),
                 alt.Tooltip("times_normal:Q", title="× ordinary day", format=".1f"),
                 alt.Tooltip("volume_ratio:Q", title="Volume × usual", format=".1f"),
                 alt.Tooltip("timing:N", title="Released")])
    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=MUTED).encode(y="z:Q")
    layers = [bars, zero]
    if np.isfinite(implied):
        lines = pd.DataFrame({"y": [implied, -implied],
                              "label": ["Implied for the next: +/-"] * 2})
        layers.append(alt.Chart(lines).mark_rule(color="#4a4a4a", strokeDash=[5, 4]).encode(
            y="y:Q", tooltip=[alt.Tooltip("label:N", title="Marker"),
                              alt.Tooltip("y:Q", title="Size", format=".1%")]))
    return alt.layer(*layers).properties(height=HEIGHT)


def event_study(frame: pd.DataFrame, normal: float) -> alt.LayerChart:
    """Median size of the daily move by session relative to earnings, with a dashed line
    at an ordinary day."""
    data = frame.assign(day=np.where(frame.offset == 0, "Earnings day", "Other days"))
    bars = alt.Chart(data).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("offset:O", title="Sessions from the earnings day",
                axis=alt.Axis(labelAngle=0)),
        y=alt.Y("median_abs_move:Q", title="Median size of move",
                axis=alt.Axis(format=".1%")),
        color=alt.Color("day:N", title=None, legend=LEGEND,
                        scale=named_scale(["Other days", "Earnings day"])),
        tooltip=[alt.Tooltip("offset:O", title="Sessions from earnings"),
                 alt.Tooltip("median_abs_move:Q", title="Median size", format=".2%"),
                 alt.Tooltip("events:Q", title="Releases")])
    rule = alt.Chart(pd.DataFrame({"y": [normal], "label": ["Ordinary day (median)"]})
                     ).mark_rule(color="#4a4a4a", strokeDash=[5, 4]).encode(
        y="y:Q", tooltip=[alt.Tooltip("label:N", title="Marker"),
                          alt.Tooltip("y:Q", title="Size", format=".2%")])
    return alt.layer(bars, rule).properties(height=HEIGHT)


def sharpe_bars(frame: pd.DataFrame, scale: alt.Scale, evidence: float) -> alt.LayerChart:
    """Each strategy's Sharpe ratio, coloured by its future, against the Sharpe ratio
    that would be evidence of an edge over the window (dashed, either side of zero)."""
    order = frame.strategy.tolist()
    edge = max(evidence, float(frame.sharpe.abs().max())) * 1.15
    bars = alt.Chart(frame).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("strategy:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("sharpe:Q", title="Sharpe ratio, net of costs",
                scale=alt.Scale(domain=[-edge, edge])),
        color=alt.Color("market:N", title=None, scale=scale, legend=LEGEND),
        tooltip=[alt.Tooltip("strategy:N", title="Strategy"),
                 alt.Tooltip("sharpe:Q", format="+.2f", title="Sharpe ratio"),
                 alt.Tooltip("t_stat:Q", format="+.2f", title="t-statistic"),
                 alt.Tooltip("long_only_sharpe:Q", format="+.2f",
                             title="Long only: Sharpe")])
    rules = alt.Chart(pd.DataFrame({"x": [-evidence, evidence]})).mark_rule(
        color=MUTED, strokeDash=[5, 4]).encode(x="x:Q")
    return alt.layer(bars, rules, _zero_rule()).properties(height=alt.Step(26))


def forward_curve(wide: pd.DataFrame, unit: str, fmt: str, scale: alt.Scale) -> alt.LayerChart:
    """Settlement by delivery month, one line per date the curve is taken on."""
    frame = wide.rename_axis("delivery").reset_index()
    long = frame.melt("delivery", var_name="series", value_name="value").dropna()
    line = alt.Chart(long).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=36)).encode(
        x=alt.X("delivery:T", title="Delivery month",
                axis=alt.Axis(format="%b %y", labelOverlap=True)),
        y=alt.Y("value:Q", title=unit, scale=alt.Scale(zero=False),
                axis=alt.Axis(format=fmt)),
        color=alt.Color("series:N", title=None, scale=scale, legend=LEGEND),
        tooltip=[alt.Tooltip("delivery:T", format="%b %Y", title="Delivery"),
                 alt.Tooltip("series:N", title="Curve on"),
                 alt.Tooltip("value:Q", format=fmt, title=unit)])
    return alt.layer(line).properties(height=HEIGHT)


def lines_with_gaps(wide: pd.DataFrame, title: str, fmt: str, scale: alt.Scale,
                    gap_days: int = 30) -> alt.LayerChart:
    """Like `lines`, but a series with no values for more than `gap_days` is drawn in
    pieces, so a stretch without data shows as a gap rather than a straight line."""
    long = _long(wide, "value").sort_values(["series", "date"])
    jumps = long.groupby("series").date.diff() > pd.Timedelta(days=gap_days)
    long["piece"] = jumps.astype(int).groupby(long.series).cumsum()
    line = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("date:T", axis=DATE_AXIS),
        y=alt.Y("value:Q", title=title, axis=alt.Axis(format=fmt)),
        color=alt.Color("series:N", title=None, scale=scale, legend=LEGEND),
        detail="piece:N",
    )
    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=MUTED).encode(y="z:Q")
    return alt.layer(zero, line, *_crosshair(wide, fmt)).properties(height=HEIGHT)
