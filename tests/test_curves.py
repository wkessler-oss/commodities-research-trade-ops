import sqlite3
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from conftest import CONTRACTS_FROM, CURVE_STEP, put_bars, put_contracts, put_series
from openpyxl import load_workbook

from commodity_platform import cli, db, quality, rolls
from commodity_platform.backtest import report as backtest_report
from commodity_platform.backtest import run as backtest_run
from commodity_platform.curves import curve, months
from commodity_platform.curves import report as curves_report
from commodity_platform.ingestion import market, runner
from commodity_platform.trading import contracts

ts = pd.Timestamp


# --- contract months ---

def test_code_and_contract_instrument(instruments):
    assert months.code(ts("2027-01-01")) == "F27"
    assert months.code(ts("2030-12-01")) == "Z30"
    c = months.contract_instrument(instruments["NG"], ts("2027-03-01"))
    assert (c.symbol, c.source_symbol, c.name) == ("NGH27", "NGH27.NYM",
                                                   "Henry Hub natural gas, Mar 2027")
    assert c.tick == instruments["NG"].tick


@pytest.mark.parametrize("symbol, day, first", [
    ("CL", "2026-12-18", "2027-01"),    # January WTI trades until 21 December
    ("CL", "2026-12-21", "2027-02"),    # its last day: not requested, the source may drop it
    ("CL", "2026-12-22", "2027-02"),
    ("BZ", "2026-12-13", "2027-02"),    # Brent's front is two months out
    ("NG", "2026-12-28", "2027-01"),
    ("NG", "2026-12-29", "2027-02"),    # third-last business day of December
    ("HO", "2026-12-30", "2027-01"),
    ("HO", "2026-12-31", "2027-02"),    # last business day of December
])
def test_listed_starts_after_the_last_trading_day(instruments, symbol, day, first):
    listed = months.listed(instruments[symbol], date.fromisoformat(day), 13)
    assert f"{listed[0]:%Y-%m}" == first
    assert len(listed) == 13
    assert all((b - a).days in (28, 29, 30, 31) for a, b in zip(listed, listed[1:],
                                                                strict=False))


@pytest.mark.parametrize("symbol", ["CL", "BZ", "NG", "HO"])
def test_fronts_agree_with_the_desk(instruments, symbol):
    sessions = pd.bdate_range("2015-01-02", "2026-11-30")
    fronts = months.fronts(instruments[symbol], sessions)
    for day in sessions[::37]:
        code, _ = contracts.front_contract(instruments[symbol], day, sessions)
        assert contracts.contract_code(symbol, fronts[day]) == code


# --- ingestion ---

def payload(symbol, closes, day0="2026-11-27"):
    stamps = [int(datetime.fromisoformat(f"{d.date()}T05:00:00+00:00").timestamp())
              for d in pd.bdate_range(day0, periods=len(closes))]
    return {"chart": {"error": None, "result": [{
        "meta": {"symbol": symbol, "currency": "USD", "dataGranularity": "1d",
                 "exchangeTimezoneName": "America/New_York"},
        "timestamp": stamps,
        "indicators": {"quote": [{"open": closes, "high": closes, "low": closes,
                                  "close": closes, "volume": [0] * len(closes)}],
                       "adjclose": [{"adjclose": closes}]}}]}}


def test_contract_rows_are_tagged_with_future_and_month(instruments):
    c = months.contract_instrument(instruments["CL"], ts("2027-02-01"))
    rows = market.parse_contract(payload("CLG27.NYM", [76.0, 76.5]), c, "CL",
                                 ts("2027-02-01"), date(2010, 1, 1),
                                 datetime(2026, 12, 1, 18, tzinfo=UTC))
    assert [(r["trade_date"], r["close"], r["root"], r["delivery"]) for r in rows] == [
        ("2026-11-27", 76.0, "CL", "2027-02"), ("2026-11-30", 76.5, "CL", "2027-02")]
    with pytest.raises(ValueError, match="source returned"):   # a different month
        market.parse_contract(payload("CLH27.NYM", [1.0]), c, "CL", ts("2027-02-01"),
                              date(2010, 1, 1), datetime(2026, 12, 1, 18, tzinfo=UTC))


def test_refresh_requests_each_month_of_each_curve(catalog):
    now = datetime(2026, 12, 21, 23, tzinfo=UTC)          # January WTI's last day
    made = [e for d, e, _ in runner.jobs(catalog, None, now) if d.table == "futures_bars"]
    assert len(made) == sum(i.curve_months for i in catalog.instruments)
    assert "CLF27" not in made and made[0] == "CLG27" and "CLG28" in made
    assert {"BZG27", "NGF27", "HOF27"} <= set(made)


def test_expired_contract_stays_stored(conn):
    rows = [{"trade_date": "2026-11-20", "open": 1, "high": 1, "low": 1, "close": 70.0,
             "volume": 5, "root": "CL", "delivery": "2026-12"}]
    db.upsert(conn, db.FUTURES, "CLZ26", rows, datetime(2026, 11, 21, tzinfo=UTC))
    # Later refreshes no longer request it; nothing removes it.
    rows = conn.execute("SELECT root, delivery, close FROM futures_bars").fetchall()
    assert [tuple(r) for r in rows] == [("CL", "2026-12", 70.0)]


# --- the curve ---

@pytest.fixture
def markets(seeded, catalog):
    return curve.load_all(seeded, catalog)


def test_structure_of_a_contango_curve(markets):
    s = curve.structure(markets["CL"])
    assert s["contracts"] == 13
    assert s["m2_vs_m1"] == pytest.approx(CURVE_STEP, abs=1e-4)
    assert s["m13_vs_m1"] == pytest.approx(12 * CURVE_STEP, abs=1e-4)
    assert s["carry_12m"] == pytest.approx(1 / (1 + 12 * CURVE_STEP) - 1, abs=1e-4)
    assert s["roll_yield_1m"] == pytest.approx(-12 * CURVE_STEP / (1 + CURVE_STEP), abs=1e-3)
    assert s["strip_12m"] == pytest.approx(s["m1"] * (1 + 5.5 * CURVE_STEP), rel=1e-4)
    assert (s["front_state"], s["state"]) == ("Flat", "Contango")


def test_backwardation_and_flat(seeded, catalog, instruments):
    close = pd.Series(80.0, pd.bdate_range("2026-01-02", "2026-11-30"))
    seeded.execute("DELETE FROM futures_bars WHERE root = 'HO'")
    put_contracts(seeded, instruments["HO"], close, step=-0.02)
    s = curve.structure(curve.load(seeded, instruments["HO"]))
    assert (s["front_state"], s["state"]) == ("Backwardation", "Backwardation")
    assert s["carry_12m"] > 0
    assert curve.state(0.005) == "Flat" and curve.state(np.nan) == "Unknown"


def test_front_contract_settlement_beats_the_continuous_series(seeded, instruments):
    """As when the source's continuous Brent moved to the next contract early."""
    m = curve.load(seeded, instruments["BZ"])
    day = m.last
    front = m.fronts[day]
    later = curve.curve_on(m, day).iloc[1]
    put_bars(seeded, "BZ", pd.concat([m.front.iloc[:-1], pd.Series([later], [day])]))
    m = curve.load(seeded, instruments["BZ"])
    stored = m.contracts.loc[day, front]
    assert curve.curve_on(m, day).iloc[0] == stored != m.front[day]
    assert curve.nearby(m, 1).price[day] == stored
    # A front contract not stored that day (its last sessions) takes the continuous price.
    m.contracts.loc[day, front] = np.nan
    assert curve.curve_on(m, day).iloc[0] == m.front[day]
    assert curve.nearby(m, 1).loc[day].tolist() == [m.front[day], curve.SOURCES["front"]]


def test_curve_starts_at_the_front_contract(markets):
    """A contract still settling past its computed last day is not part of the curve."""
    m = markets["CL"]
    expired = m.fronts[m.last] - pd.DateOffset(months=1)
    m.contracts.loc[m.last, expired] = 99.0
    today = curve.curve_on(m, m.last)
    assert today.index[0] == m.fronts[m.last] and expired not in today.index


def test_nearby_sources_and_the_gap(markets, all_series):
    m = markets["CL"]
    second = curve.nearby(m, 2)
    ended = ts(all_series["RCLC2"].ended)
    eia = second[second.source == curve.SOURCES["eia"]]
    stored = second[second.source == curve.SOURCES["contracts"]]
    assert eia.index[-1] == ended and stored.index[0] >= ts(CONTRACTS_FROM)
    gap = second[(second.index > ended) & (second.index < ts(CONTRACTS_FROM))]
    assert len(gap) > 400 and gap.price.isna().all()
    # Each source is the same contract: contract 2 is one step above the front (prices
    # are stored to four decimals).
    assert np.allclose((second.price / m.front - 1).dropna(), CURVE_STEP, atol=1e-5)


def test_history_and_coverage(markets):
    h = curve.history(markets["NG"])
    assert list(h.columns) == ["m1", "m2", "m2_vs_m1", "source_m2", "m3", "m3_vs_m1", "m13",
                               "m13_vs_m1"]
    assert np.allclose(h.m3_vs_m1.dropna(), 2 * CURVE_STEP, atol=1e-5)
    assert h.m13.first_valid_index() >= ts(CONTRACTS_FROM)
    assert curve.spans(h.index[h.source_m2 == curve.SOURCES["eia"]]) == "Jan 2018 to Apr 2024"


def test_spans():
    days = pd.to_datetime(["2010-01-04", "2010-02-01", "2024-04-05", "2026-11-02",
                           "2026-11-30"])
    assert curve.spans(days[[0, 2]]) == "Jan 2010 and Apr 2024"
    assert curve.spans(days) == "Jan 2010 to Feb 2010 and Apr 2024 and Nov 2026"
    assert curve.spans(pd.DatetimeIndex([])) == "none"


def test_moves_compare_the_same_contract(seeded, instruments):
    m = curve.load(seeded, instruments["CL"])
    out = curve.moves(m).set_index("contract")
    month_ago = m.front.index[m.front.index <= m.last - pd.DateOffset(months=1)][-1]
    for _, row in out.iterrows():
        delivery = ts(row.delivery)
        then = (m.contracts.loc[month_ago].get(delivery, np.nan)
                if delivery != m.fronts[month_ago] else m.front[month_ago])
        assert row.month_ago == pytest.approx(then, nan_ok=True)
        assert row.chg_month_ago == pytest.approx(row.price - then, nan_ok=True)
    # Contracts were not stored a year ago in the seed: blank, not zero.
    assert out.year_ago.isna().all()
    assert out.position.tolist() == list(range(1, 14))


def test_spreads_and_the_winter_spread(markets):
    s = curve.spreads(markets["NG"]).set_index("spread")
    m1 = curve.structure(markets["NG"])["m1"]
    assert s.loc["M1-M2", "today"] == pytest.approx(-m1 * CURVE_STEP, abs=2e-4)
    assert s.loc["M1-M13", "pct_of_front"] == pytest.approx(-12 * CURVE_STEP, abs=1e-4)
    near, far = curve.winter_spread(markets["NG"])
    assert (near.month, far.month) == (3, 4)
    spread = curve.fixed_spread(markets["NG"], near, far)
    table = markets["NG"].contracts
    assert spread.iloc[-1] == pytest.approx(table[near].iloc[-1] - table[far].iloc[-1])
    assert spread.name == f"NGH{near.year % 100}-NGJ{far.year % 100}"
    # Without April on the curve there is no pair to quote.
    markets["NG"].contracts.loc[markets["NG"].last, far] = np.nan
    assert curve.winter_spread(markets["NG"]) is None


def test_brent_wti_by_delivery_month(markets):
    out = curve.brent_wti(markets)
    bz, cl = curve.curve_on(markets["BZ"], markets["BZ"].last), curve.curve_on(
        markets["CL"], markets["CL"].last)
    for _, row in out.iterrows():
        assert row.spread == pytest.approx(bz[row.delivery] - cl[row.delivery])
    # Only months both curves hold: Brent starts a month later.
    assert set(out.delivery) == set(bz.index) & set(cl.index)


def test_as_of_hides_later_settlements(seeded, instruments):
    cutoff = date(2026, 9, 30)
    m = curve.load(seeded, instruments["CL"], cutoff)
    assert m.last <= ts(cutoff) and m.contracts.index.max() <= ts(cutoff)
    # EIA values are used only once published (nine days after each session).
    early = curve.load(seeded, instruments["CL"], date(2024, 4, 10))
    assert early.eia[2].index[-1] <= ts("2024-04-01")


# --- the roll gap ---

def roll_market(instruments):
    """WTI around the December 2026 expiry (20 November), contract by contract."""
    inst = instruments["CL"]
    sessions = pd.bdate_range("2026-10-01", "2026-12-31")
    front = pd.Series(np.linspace(60, 70, len(sessions)), sessions)
    fronts = months.fronts(inst, sessions)
    rng = np.random.default_rng(3)
    table = pd.DataFrame({m: 60 + rng.normal(0, 1, len(sessions)).cumsum()
                          for m in pd.date_range("2026-11-01", "2027-03-01", freq="MS")},
                         index=sessions)
    for day in sessions:                  # front contract settles at the continuous price
        table.loc[day, fronts[day]] = front[day]
    return curve.Market(inst, front, table, fronts, {})


def test_rolled_returns_follow_contract_two_then_the_new_front(instruments):
    m = roll_market(instruments)
    out = curve.rolled_returns(m)
    expiry = ts("2026-11-20")
    assert expiry in rolls.expiries("wti", m.front.index)
    jan = ts("2027-01-01")
    window = list(out.index[(out.index >= ts("2026-11-18")) & (out.index <= ts("2026-11-23"))])
    assert window == list(pd.to_datetime(["2026-11-18", "2026-11-19", "2026-11-20",
                                          "2026-11-23"]))
    c = m.contracts[jan]
    for day in window[:3]:               # still before the switch: January is contract 2
        prev = m.front.index[m.front.index.get_loc(day) - 1]
        assert out[day] == pytest.approx(c[day] / c[prev] - 1)
    # The session after: January is the front, compared with its own last settlement.
    assert out[ts("2026-11-23")] == pytest.approx(c[ts("2026-11-23")] / c[expiry] - 1)


def test_rolled_returns_are_blank_without_contract_two(instruments):
    m = roll_market(instruments)
    m.contracts = m.contracts.drop(columns=[ts("2027-01-01")])
    out = curve.rolled_returns(m)
    assert out[ts("2026-11-18"):ts("2026-11-20")].isna().all()


def test_roll_gap_respects_the_cutoff(seeded, catalog):
    bt = backtest_run.run(seeded, catalog, date(2025, 6, 30))
    for rolled in bt.rolled.values():
        assert rolled.index.max() <= ts("2025-06-30")


def test_roll_gap_table(seeded, catalog):
    bt = backtest_run.run(seeded, catalog)
    gap = backtest_report.roll_gap(bt).set_index("strategy")
    assert len(gap) == len(bt.strategies) + 3
    s = bt.strategies[0]
    row = gap.loc[s.name]
    net = backtest_run.window(s.daily.net, bt)
    rolled = bt.rolled[s.market.symbol]
    blocked = net.index.intersection(rolled.index)
    known = rolled[blocked].dropna()
    held = s.daily.position.shift(1)
    extra = (held[known.index] * known).sum()
    years = len(net) / 252
    assert row.roll_sessions == len(blocked)
    assert row.covered == pytest.approx(len(known) / len(blocked))
    assert row.gap_return == pytest.approx(extra / years / row.covered)
    held_net = net + (held[known.index] * known).reindex(net.index).fillna(0.0)
    assert row.sharpe_held == pytest.approx(backtest_report.engine.stats(held_net)["sharpe"])
    assert row.sharpe_held != pytest.approx(row.sharpe)
    earned = held[known.index] * known
    assert row.gap_t == pytest.approx(earned.mean() / earned.std() * np.sqrt(len(earned)))
    # With no rolled returns known, holding through rolls changes nothing.
    bt.rolled = {k: v * np.nan for k, v in bt.rolled.items()}
    empty = backtest_report.roll_gap(bt)
    assert (empty.covered == 0).all() and (empty.sharpe_held == empty.sharpe).all()
    assert backtest_report.gap_coverage(bt) == "CL none; NG none; HO none"


# --- quality ---

def test_seeded_curves_pass_the_checks(seeded, catalog):
    found = quality.collect(seeded, catalog, date(2026, 12, 1))
    assert not [f for f in found if f.check in ("front_contract", "missing_contract",
                                                "stale", "resumed")]


def test_continuous_series_on_another_contract_is_flagged(seeded, instruments):
    m = curve.load(seeded, instruments["BZ"])
    day = m.last
    second = curve.curve_on(m, day).iloc[1]
    put_bars(seeded, "BZ", pd.concat([m.front.iloc[:-1], pd.Series([second], [day])]))
    found = list(quality.check_front_contract(curve.load(seeded, instruments["BZ"])))
    assert [(f.check, f.severity, f.entity, f.period) for f in found] == [
        ("front_contract", "warning", "BZ", f"{day.date()}")]
    code = contracts.contract_code("BZ", m.fronts[day])
    assert "contract M2's" in found[0].detail and code in found[0].detail


def test_a_missing_month_of_the_latest_curve_is_an_error(seeded, instruments):
    m = curve.load(seeded, instruments["NG"])
    gone = contracts.contract_code("NG", m.fronts[m.last] + pd.DateOffset(months=4))
    seeded.execute("DELETE FROM futures_bars WHERE contract = ? AND trade_date = ?",
                   (gone, f"{m.last.date()}"))
    found = list(quality.check_curve(curve.load(seeded, instruments["NG"])))
    assert [(f.check, f.severity, f.entity) for f in found] == [
        ("missing_contract", "error", gone)]
    seeded.execute("DELETE FROM futures_bars WHERE root = 'NG'")
    found = list(quality.check_curve(curve.load(seeded, instruments["NG"])))
    assert [(f.check, f.severity) for f in found] == [("no_data", "error")]


def test_an_ended_series_is_not_stale_but_resuming_is_flagged(all_series):
    s = all_series["RNGC2"]
    old = pd.Series(3.0, pd.bdate_range("2024-01-02", "2024-04-05"))
    assert list(quality.check_series(old, s, date(2026, 12, 1))) == []
    resumed = pd.concat([old, pd.Series([3.1], [ts("2026-11-30")])])
    found = list(quality.check_series(resumed, s, date(2026, 12, 1)))
    assert [(f.check, f.severity) for f in found] == [("resumed", "warning")]


# --- report and command ---

def test_report_tables(seeded, catalog):
    c = curve.run(seeded, catalog)
    t = curves_report.tables(c)
    assert list(t) == ["Structure", "Curves", "Spreads", "Brent-WTI by month",
                       "Front-end history"]
    assert list(t["Structure"].symbol) == ["CL", "BZ", "NG", "HO"]
    assert len(t["Curves"]) == 4 * 13
    assert t["Spreads"].spread.iloc[-1].endswith("(end of winter)")
    history = t["Front-end history"]
    assert history.groupby("symbol").date.apply(lambda d: d.is_monotonic_increasing).all()
    # EIA's years have M2 but no M13, and are kept.
    cl = history[history.symbol == "CL"]
    assert cl.date.min() < date(2019, 1, 1) and cl.m13.isna().iloc[0]
    notes = dict(curves_report.notes(c, datetime(2026, 12, 1, tzinfo=UTC)).to_numpy())
    assert "EIA Jan 2018 to Apr 2024" in notes["History"]
    assert curves_report.decimals(c) == {"CL": 2, "BZ": 2, "NG": 3, "HO": 4}
    text = curves_report.for_terminal(t["Structure"], curves_report.decimals(c))
    ho = t["Structure"].set_index("symbol").loc["HO", "m1"]
    assert f"{ho:.4f}" in text and "Contango" in text


def test_curves_need_stored_contracts(seeded, catalog):
    # Contracts stored, but none for the latest session: a failed download.
    seeded.execute("DELETE FROM futures_bars WHERE root = 'CL' AND trade_date = "
                   "(SELECT max(trade_date) FROM futures_bars)")
    with pytest.raises(ValueError, match="No CL contract months"):
        curve.run(seeded, catalog)
    seeded.execute("DELETE FROM futures_bars WHERE root = 'CL'")
    with pytest.raises(ValueError, match="No CL contract months"):
        curve.run(seeded, catalog)


def test_cli_writes_the_workbook(seeded, tmp_path, monkeypatch, capsys):
    path = tmp_path / "platform.db"
    disk = sqlite3.connect(path)
    seeded.backup(disk)
    disk.close()
    monkeypatch.setenv("COMMODITY_DB", str(path))
    out = tmp_path / "curves.xlsx"
    assert cli.main(["curves", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Structure" in text and "Spreads" in text and "NGH" in text
    book = load_workbook(out)
    assert book.sheetnames == ["Notes", "Structure", "Curves", "Spreads",
                               "Brent-WTI by month", "Front-end history"]
    sheet = book["Structure"]
    header = [c.value for c in sheet[1]]
    assert sheet.cell(2, header.index("Carry, 12 months (long)") + 1).number_format == "0.0%"
    assert sheet.cell(2, header.index("Front (M1)") + 1).number_format == "#,##0.00##"


def test_cli_reports_missing_contracts(conn, tmp_path, monkeypatch, capsys, catalog):
    path = tmp_path / "platform.db"
    seed_conn = sqlite3.connect(path)
    seed_conn.close()
    monkeypatch.setenv("COMMODITY_DB", str(path))
    disk = db.connect(path)
    db.init(disk, catalog)
    put_bars(disk, "CL", pd.Series(70.0, pd.bdate_range("2026-01-02", "2026-11-30")))
    put_series(disk, "RCLC2", pd.Series(70.5, pd.bdate_range("2024-01-02", "2024-04-05")))
    disk.close()
    assert cli.main(["curves"]) == 1
    assert "run `cplat refresh`" in capsys.readouterr().out
