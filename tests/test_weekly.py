import json
import re
from datetime import date, datetime, timedelta

import altair as alt
import pandas as pd
import pytest
from conftest import NOW, seed
from test_dashboard import build_desk

from commodity_platform import cli, db, quality
from commodity_platform.config import load_catalog
from commodity_platform.dashboard import backtest_view as bv
from commodity_platform.dashboard import data as dd
from commodity_platform.dashboard import risk_view as rv
from commodity_platform.weekly import page
from commodity_platform.weekly import sections as ws

ORDER = ["markets", "curves", "fundamentals", "forecast", "signals", "desk", "quality"]


@pytest.fixture(scope="module")
def desk_store(tmp_path_factory):
    return build_desk(tmp_path_factory.mktemp("weekly") / "platform.db", reconcile=True)


@pytest.fixture(scope="module")
def built(desk_store):
    conn = dd.connect_read_only(desk_store)
    yield conn, ws.build(conn, load_catalog(), NOW)
    conn.close()


@pytest.fixture(scope="module")
def report(built):
    return built[1]


@pytest.fixture(scope="module")
def html(report):
    return page.render(report)


def section(report, key):
    return next(s for s in report.sections if s.key == key)


def blocks(s):
    for b in s.blocks:
        yield from (b.blocks if isinstance(b, ws.Grid) else [b])


def table(s, title):
    return next(b for b in blocks(s) if isinstance(b, ws.Table) and b.title == title)


def tile(s, label):
    return next(t for t in s.tiles if t.label == label)


# --- the week -----------------------------------------------------------------------------


def test_week_runs_seven_days_to_the_latest_close(built, report):
    conn, _ = built
    latest = conn.execute("SELECT max(trade_date) FROM daily_bars").fetchone()[0]
    assert report.end == date.fromisoformat(latest)
    assert report.start == report.end - timedelta(days=7)


def test_in_week_excludes_the_start_close_and_includes_the_end():
    dates = pd.to_datetime(["2026-11-20", "2026-11-23", "2026-11-27", "2026-11-30"])
    got = ws.in_week(dates, date(2026, 11, 20), date(2026, 11, 27))
    assert got.tolist() == [False, True, True, False]


def test_sections_in_order_and_only_the_desk_is_simulated(report):
    assert [s.key for s in report.sections] == ORDER
    assert [s.key for s in report.sections if s.simulated] == ["desk"]
    assert section(report, "desk").intro.startswith("Simulated.")
    assert any(h.startswith("Simulated desk:") for h in report.highlights)


def test_every_section_has_content(report):
    for s in report.sections:
        assert s.tiles or s.blocks, s.key
        assert "No " not in s.intro[:3], (s.key, s.intro)


def test_price_tiles_show_the_week_return(built, report):
    conn, _ = built
    prices = dd.load(conn, load_catalog(), None).tables["Prices"]
    s = section(report, "markets")
    assert [t.label for t in s.tiles] == [dd.SHORT[k] for k in prices.index]
    wti = tile(s, "WTI")
    assert wti.note.startswith(ws.pct(prices.loc["CL", "ret_1w"]))
    assert "WTI " + ws.pct(prices.loc["CL", "ret_1w"]) in s.highlights[0]


# --- the desk -----------------------------------------------------------------------------


def test_desk_week_agrees_with_the_risk_run(built, report):
    conn, _ = built
    r = rv.load(conn)
    daily = rv.daily(r)
    week = daily[ws.in_week(daily.index, report.start, report.end)]
    s = section(report, "desk")
    assert tile(s, "P&L on the week").value == ws.usd(week.pnl.sum(), sign=True)
    assert tile(s, "VaR 99%, 1 day").value == ws.usd(daily.var_99.iloc[-1])
    shown = table(s, "The week, close by close").frame
    assert list(shown.index) == [d.date() for d in week.index]
    assert shown.pnl.tolist() == pytest.approx(week.pnl.tolist())
    alerts = r.stored["alerts"]
    eod = alerts[(alerts.stage == "END_OF_DAY") & (alerts.action == "BREACH")]
    expected = int(ws.in_week(eod.date, report.start, report.end).sum())
    assert tile(s, "Limit breaches this week").value == str(expected)
    assert sum(int(v) for v in shown.breaches) == expected
    for column in ("breaches", "breaks_raised", "breaks_resolved"):
        assert all(re.fullmatch(r"\d+|–", v) for v in shown[column]), column


def test_stress_table_is_the_last_close(built, report):
    conn, _ = built
    stress = rv.load(conn).sheets["Stress tests"]
    last = stress[stress.date == stress.date.max()]
    s = section(report, "desk")
    shown = next(b for b in blocks(s) if isinstance(b, ws.Table)
                 and b.title.startswith("Stress tests")).frame
    assert sorted(shown.scenario) == sorted(last.scenario)
    assert tile(s, "Worst stress test").value == ws.usd(last.pnl_worst.min(), sign=True)


def test_breaks_by_category_count_the_week(built, report):
    conn, _ = built
    breaks = pd.read_sql("SELECT * FROM recon_breaks", conn)
    breaks = breaks[breaks.kind == "break"]
    raised = int(ws.in_week(breaks.opened_on, report.start, report.end).sum())
    resolved = int(ws.in_week(breaks.resolved_on, report.start, report.end).sum())
    shown = table(section(report, "desk"), "Reconciliation breaks by category").frame
    assert shown.raised.sum() == raised
    assert shown.resolved.sum() == resolved
    assert shown.open_now.sum() == int((breaks.status == "OPEN").sum())
    note = tile(section(report, "desk"), "Reconciliation breaks").note
    assert note == f"{raised} raised, {resolved} resolved this week"


def test_counts_with_a_gap_stay_whole_numbers():
    assert ws.whole(pd.Series([2.0, float("nan"), 0.0])) == ["2", "–", "0"]


# --- signals ------------------------------------------------------------------------------


def test_a_week_earlier_is_the_decision_at_the_start(built, report):
    conn, _ = built
    b = bv.load(conn, load_catalog(), None)
    shown = table(section(report, "signals"), "What each strategy holds now").frame
    for strategy in b.bt.strategies:
        d = strategy.decisions[strategy.decisions.index <= pd.Timestamp(report.start)]
        row = shown[shown.strategy == strategy.name].iloc[0]
        assert row.a_week_ago == ws.READING[float(d.reading.iloc[-1])]
    changed = (shown.reading != shown.a_week_ago).sum()
    line = next(h for h in report.highlights if h.startswith("Signals:"))
    assert (f"{changed} of {len(shown)} changed" in line if changed
            else line.startswith("Signals: none"))


# --- the page -----------------------------------------------------------------------------


def specs(html: str) -> dict:
    return json.loads(re.search(r"const specs = (\{.*?\});\n", html, re.S).group(1))


def test_page_has_every_section_and_chart(report, html):
    for key in ORDER:
        assert f'<section id="{key}"' in html
        assert f'href="#{key}"' in html
    charts = [b for s in report.sections for b in blocks(s) if isinstance(b, ws.Chart)]
    drawn = specs(html)
    assert len(drawn) == len(charts) == html.count('class="chart"') > 5
    for spec in drawn.values():
        assert spec["width"] == "container"
        assert spec["config"]["autosize"]["type"] == "fit"
    for highlight in report.highlights:
        assert page.escape(highlight) in html


def test_page_marks_the_desk_simulated(html):
    desk = re.search(r'<section id="desk".*?</section>', html, re.S).group(0)
    assert 'class="simulated"' in desk and '<span class="badge">Simulated</span>' in desk
    assert html.count("badge") == html.count('<span class="badge">Simulated</span>') + 1


def test_page_pins_the_chart_libraries_to_altair(html):
    for name, version in (("vega", alt.VEGA_VERSION), ("vega-lite", alt.VEGALITE_VERSION),
                          ("vega-embed", alt.VEGAEMBED_VERSION)):
        assert f'src="{page.CDN}/{name}@{version}"' in html


def test_tables_have_no_missing_value_text(html):
    cells = re.findall(r"<td[^>]*>(.*?)</td>", html, re.S)
    assert cells
    for text in cells:
        assert text.strip() not in {"nan", "NaN", "None", "NaT", "<NA>"}, text


def test_tables_right_align_numbers_and_use_minus_signs():
    frame = pd.DataFrame({"name": ["a", "b"], "change": [-1.5, 2.0],
                          "price": ["−0.250", "–"], "note": ["x", "y"]})
    out = page.table_html(ws.Table(frame), "t1")
    assert re.search(r'<td [^>]*class="data row0 col1 num"[^>]*>\s*−1.5', out)
    assert re.search(r'class="data row0 col2 num"', out)          # a number as text
    assert not re.search(r'class="data row0 col3 num"', out)
    assert not re.search(r">\s*-\d", out)


def test_text_is_escaped():
    s = ws.Section("x", "A <b> title", intro="Uses `cplat <x>` & more",
                   tiles=[ws.Tile("<i>", "1 < 2", "a & b")])
    out = page.render(ws.Report(date(2026, 11, 20), date(2026, 11, 27),
                                datetime(2026, 11, 28, 1, 0), [s]))
    assert "A &lt;b&gt; title" in out and "<b>" not in out
    assert "<code>cplat &lt;x&gt;</code> &amp; more" in out
    assert "1 &lt; 2" in out and "<i>" not in out


def test_formatting_helpers():
    assert ws.usd(1_371_855) == "$1.37m"
    assert ws.usd(-238_431) == "−$238k"
    assert ws.usd(61_000, sign=True) == "+$61k"
    assert ws.usd(0.4, sign=True) == "$0"
    assert ws.pct(-0.0716) == "−7.2%"
    assert ws.signed(-23, unit="bcf") == "−23 bcf"
    assert ws.count(1, "break") == "1 break"
    assert ws.count(3, "breach", "breaches") == "3 breaches"
    assert ws.day("2026-12-11") == "Fri 11 Dec"


# --- without a desk, and the command ------------------------------------------------------


@pytest.fixture(scope="module")
def market_store(tmp_path_factory):
    path = tmp_path_factory.mktemp("market") / "platform.db"
    catalog = load_catalog()
    conn = db.connect(path)
    db.init(conn, catalog)
    seed(conn, catalog)
    quality.run(conn, catalog, NOW)
    conn.close()
    return path


def test_without_a_simulated_desk_the_page_says_so(market_store):
    conn = dd.connect_read_only(market_store)
    try:
        report = ws.build(conn, load_catalog(), NOW)
    finally:
        conn.close()
    desk = section(report, "desk")
    assert desk.intro.startswith("No simulated desk") and not desk.blocks
    assert not any(h.startswith("Simulated desk") for h in report.highlights)
    assert '<section id="desk" class="simulated">' in page.render(report)


def test_an_empty_store_is_refused(conn, catalog):
    with pytest.raises(ValueError, match="No prices stored"):
        ws.build(conn, catalog, NOW)


def test_command_writes_the_page(desk_store, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("COMMODITY_DB", str(desk_store))
    assert cli.main(["report", "--out", str(tmp_path / "site")]) == 0
    written = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    assert written.startswith("<!doctype html>")
    out = capsys.readouterr().out
    assert "Weekly report, week to" in out and "- Simulated desk:" in out
