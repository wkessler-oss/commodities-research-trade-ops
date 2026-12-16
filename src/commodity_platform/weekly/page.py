"""The weekly report as one static HTML page.

Tables are formatted as the dashboard formats them. Charts are the dashboard's Altair
charts, drawn in the browser by Vega-Embed from a CDN, pinned to the versions the
installed Altair writes. Every number in a chart's headline is also in a table, so the
page still reads without JavaScript.
"""

from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd

from ..dashboard import tables
from .sections import Chart, Grid, Report, Section, Table, day

REPOSITORY = "https://github.com/wkessler-oss/commodities-research-trade-ops"
CDN = "https://cdn.jsdelivr.net/npm"
SCRIPTS = [f"{CDN}/vega@{alt.VEGA_VERSION}", f"{CDN}/vega-lite@{alt.VEGALITE_VERSION}",
           f"{CDN}/vega-embed@{alt.VEGAEMBED_VERSION}"]
# A formatted number in a text column (a price in its own decimals): right-aligned.
NUMBER = re.compile(r"^[+−-]?[\d,]*\.?\d+%?$")
BLANK = {"", "–"}
NEGATIVE = re.compile(r">\s*-([\d$])")
WRAP_AFTER = 40             # characters: a longer text column may wrap; others stay on one line
CHART_CONFIG = {
    "autosize": {"type": "fit", "contains": "padding"},
    "background": "transparent",
    "font": "system-ui, -apple-system, 'Segoe UI', sans-serif",
    "view": {"stroke": None},
    "axis": {"labelColor": "#55585e", "titleColor": "#55585e", "gridColor": "#e8e8e4",
             "domainColor": "#c9c9c4", "tickColor": "#c9c9c4", "labelFontSize": 11,
             "titleFontSize": 11, "titleFontWeight": "normal"},
    "legend": {"labelColor": "#2b2d31", "labelFontSize": 12},
}

CSS = """
:root { color-scheme: light; --ink: #1f2124; --muted: #5f636a; --line: #e4e4df;
  --paper: #ffffff; --ground: #f6f6f3; --accent: #257de0; --sim: #f2a600;
  --sim-ground: #fff7e0; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--ground); color: var(--ink);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
a { color: var(--accent); }
header, main, footer { max-width: 1180px; margin: 0 auto; padding: 0 24px; }
header { padding-top: 40px; padding-bottom: 8px; }
h1 { font-size: 30px; line-height: 1.2; margin: 0 0 6px; letter-spacing: -0.01em; }
.dek { color: var(--muted); margin: 0; }
nav { display: flex; flex-wrap: wrap; gap: 6px 18px; margin: 18px 0 0; font-size: 14px; }
nav a { text-decoration: none; }
nav a:hover { text-decoration: underline; }
.brief { background: var(--paper); border: 1px solid var(--line); border-radius: 10px;
  padding: 18px 24px; margin: 24px 0 8px; }
.brief h2 { font-size: 16px; margin: 0 0 8px; }
.brief ul { margin: 0; padding-left: 20px; }
.brief li { margin: 4px 0; }
section { background: var(--paper); border: 1px solid var(--line); border-radius: 10px;
  padding: 22px 24px 26px; margin: 18px 0; }
section.simulated { border-top: 4px solid var(--sim); }
h2 { font-size: 21px; margin: 0 0 6px; }
h3 { font-size: 15px; margin: 0 0 6px; }
.intro { color: var(--muted); max-width: 860px; margin: 0 0 16px; }
.badge { display: inline-block; background: var(--sim-ground); color: #6b4b00;
  border: 1px solid #f0d58a; border-radius: 999px; font-size: 12px; font-weight: 600;
  padding: 1px 10px; margin-left: 8px; vertical-align: 3px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr));
  gap: 10px; margin: 0 0 18px; }
.tile { border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; }
.tile .label { color: var(--muted); font-size: 13px; }
.tile .value { font-size: 21px; font-weight: 600; font-variant-numeric: tabular-nums;
  margin: 2px 0; }
.tile .note { color: var(--muted); font-size: 12.5px; }
.block { margin: 18px 0 0; min-width: 0; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
  gap: 22px; }
.chart { width: 100%; min-height: 120px; }
.caption { color: var(--muted); font-size: 13px; margin: 6px 0 0; max-width: 860px; }
.scroll { overflow-x: auto; }
table.data { border-collapse: collapse; font-size: 13.5px;
  font-variant-numeric: tabular-nums; }
table.data th, table.data td { padding: 5px 10px; border-bottom: 1px solid var(--line);
  text-align: left; vertical-align: top; white-space: nowrap; }
table.data th { white-space: normal; min-width: 5.5em; }
table.data td.wrap { white-space: normal; min-width: 200px; }
table.data th { color: var(--muted); font-weight: 600; font-size: 12.5px;
  border-bottom: 1px solid #cfcfca; }
table.data td.num { text-align: right; }
table.data tbody tr:hover { background: #f3f6fb; }
noscript p { background: var(--sim-ground); padding: 8px 12px; border-radius: 6px; }
footer { color: var(--muted); font-size: 13px; padding-top: 6px; padding-bottom: 48px; }
@media (max-width: 560px) { .grid { grid-template-columns: 1fr; }
  .tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  header, main, footer { padding: 0 14px; } section { padding: 18px 14px; } }
"""


def table_html(t: Table, uid: str) -> str:
    styler = tables.styled(t.frame, scale_by_row=t.scale_by_row, labels=t.labels)
    shown = styler.data
    numeric = [c for c in shown.columns if _numeric(shown[c])]
    classes = pd.DataFrame("", index=shown.index, columns=shown.columns)
    for c in shown.columns:
        if c in numeric:
            classes[c] = "num"
        elif shown[c].astype(str).str.len().max() > WRAP_AFTER:
            classes[c] = "wrap"
    positions = {c: i for i, c in enumerate(shown.columns)}
    styler = (styler.hide(axis="index").set_td_classes(classes).set_uuid(uid)
              .set_table_styles([{"selector": f"th.col{positions[c]}",
                                  "props": "text-align: right"} for c in numeric]))
    # A minus sign, not a hyphen, before a number: as in the rest of the page.
    return NEGATIVE.sub(r">−\1", styler.to_html(table_attributes='class="data"'))


def _numeric(column: pd.Series) -> bool:
    """Numbers, or numbers already formatted as text, with at least one present."""
    if pd.api.types.is_numeric_dtype(column):
        return True
    text = column.astype(str)
    return (text.map(lambda v: v in BLANK or bool(NUMBER.match(v))).all()
            and not text.isin(BLANK).all())


def chart_spec(c: Chart) -> dict:
    spec = c.chart.properties(width="container").to_dict()
    spec["config"] = {**CHART_CONFIG, **spec.get("config", {})}
    return spec


def _block(b: Table | Chart | Grid, n: list[int], specs: dict[str, dict]) -> str:
    if isinstance(b, Grid):
        inner = "".join(_block(x, n, specs) for x in b.blocks)
        return f'<div class="grid">{inner}</div>'
    n[0] += 1
    uid = f"b{n[0]}"
    title = f"<h3>{escape(b.title)}</h3>" if b.title else ""
    caption = f'<p class="caption">{_text(b.caption)}</p>' if b.caption else ""
    if isinstance(b, Chart):
        specs[uid] = chart_spec(b)
        body = f'<div class="chart" id="{uid}" role="img" aria-label="{escape(b.title)}"></div>'
    elif b.frame.empty:
        body = ""
    else:
        body = f'<div class="scroll">{table_html(b, uid)}</div>'
    return f'<div class="block">{title}{body}{caption}</div>'


def _text(text: str) -> str:
    """Escape, then show `code` spans as code."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", escape(text))


def _tiles(s: Section) -> str:
    if not s.tiles:
        return ""
    cells = "".join(
        f'<div class="tile"><div class="label">{escape(t.label)}</div>'
        f'<div class="value">{escape(t.value)}</div>'
        + (f'<div class="note">{escape(t.note)}</div>' if t.note else "") + "</div>"
        for t in s.tiles)
    return f'<div class="tiles">{cells}</div>'


def _section(s: Section, n: list[int], specs: dict[str, dict]) -> str:
    badge = '<span class="badge">Simulated</span>' if s.simulated else ""
    intro = f'<p class="intro">{_text(s.intro)}</p>' if s.intro else ""
    blocks = "".join(_block(b, n, specs) for b in s.blocks)
    kind = ' class="simulated"' if s.simulated else ""
    return (f'<section id="{s.key}"{kind}><h2>{escape(s.title)}{badge}</h2>{intro}'
            f"{_tiles(s)}{blocks}</section>")


def render(report: Report) -> str:
    n, specs = [0], {}
    body = "".join(_section(s, n, specs) for s in report.sections)
    nav = "".join(f'<a href="#{s.key}">{escape(s.title)}</a>' for s in report.sections)
    brief = "".join(f"<li>{escape(h)}</li>" for h in report.highlights)
    end, start = report.end, report.start
    title = f"Commodities weekly report: week to {day(end)} {end.year}"
    generated = report.generated.strftime("%Y-%m-%d %H:%M")
    scripts = "".join(f'<script src="{src}"></script>' for src in SCRIPTS)
    # "</" inside a script would end it early.
    data = json.dumps(specs, separators=(",", ":")).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<meta name="description" content="US crude, natural gas and distillate: prices, futures
curves, EIA stocks, a gas storage forecast, signal backtests and a simulated desk's risk.">
<style>{CSS}</style>
{scripts}
</head>
<body>
<header>
<h1>Commodities weekly report</h1>
<p class="dek">Week to {escape(day(end))} {end.year}: changes from the close on
{escape(day(start))} to the close on {escape(day(end))}. US crude, natural gas and
distillate. Market data and fundamentals are real; the desk section is simulated.</p>
<nav>{nav}</nav>
</header>
<main>
<noscript><p>The charts need JavaScript. Every figure they headline is also in a
table.</p></noscript>
<div class="brief"><h2>The week in brief</h2><ul>{brief}</ul></div>
{body}
</main>
<footer>
<p>Generated {generated} UTC by the weekday refresh, with <code>cplat report</code>, from
the store it had just updated. Sources: US Energy Information Administration (fundamentals,
spot prices), NOAA Climate Prediction Center (degree days) and Yahoo Finance (futures,
single contract months, ETFs). Simulated: the desk's orders, positions, counterparty files
and clearing statements. Code, method and tests: <a href="{REPOSITORY}">the
repository</a>.</p>
</footer>
<script>
const specs = {data};
for (const [id, spec] of Object.entries(specs)) {{
  vegaEmbed("#" + id, spec, {{actions: false, renderer: "svg"}}).catch(console.error);
}}
</script>
</body>
</html>
"""


def write(report: Report, out: Path) -> Path:
    """Write the page as `index.html` in the directory `out`."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "index.html"
    path.write_text(render(report), encoding="utf-8")
    return path
