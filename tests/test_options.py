"""The options view: implied volatility, the smile, the earnings move, past earnings days.

Option quotes are priced from a known smile with a known earnings move, so the view must
give back the numbers that made them.
"""

import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from conftest import NOW
from openpyxl import load_workbook

from commodity_platform import cli, db
from commodity_platform.config import load_catalog
from commodity_platform.equity import options as op
from commodity_platform.equity import options_report
from commodity_platform.ingestion import options as source
from commodity_platform.ingestion import runner, sec

DAY = date(2026, 11, 30)                    # a Monday: the snapshot
SPOT, DIVIDEND_YIELD, BILL_YIELD = 50.0, 0.03, 4.0
ORDINARY, EVENT_SD = 0.30, 0.06             # ordinary vol, earnings-day standard deviation
SKEW, CURVE = -0.10, 0.20                   # smile: vol = atm + SKEW k + CURVE k^2
SPREAD = 0.03                               # bid and ask 3% either side of the price
# Results after the close, quarterly; the one four quarters back sets the next date.
RELEASES = ["2025-02-24T21:05:00.000Z", "2025-05-05T21:05:00.000Z",
            "2025-08-04T21:05:00.000Z", "2025-11-03T21:05:00.000Z",
            "2026-02-23T21:05:00.000Z", "2026-05-04T21:05:00.000Z",
            "2026-08-03T21:05:00.000Z", "2026-11-02T21:05:00.000Z"]
NEXT = date(2027, 2, 23)                    # 2026-02-23 + 52 weeks, after the close
EXPIRIES = [date(2026, 12, 18), date(2027, 1, 15), date(2027, 3, 19), date(2027, 6, 18)]
PLANTED = [0.05, -0.04, 0.03, -0.10, 0.02, -0.05, 0.04, -0.03]   # mean 4.5%, median 4%


def atm_vol(expiry: date, event: date = NEXT, day: date = DAY) -> float:
    """Ordinary variance, plus the earnings day's for an expiry on or after it."""
    years = (expiry - day).days / 365
    extra = EVENT_SD ** 2 / years if expiry >= event else 0.0
    return math.sqrt(ORDINARY ** 2 + extra)


def chain_rows(day: date = DAY, spot: float = SPOT, expiries=EXPIRIES, spread=SPREAD,
               vol=atm_vol) -> list[dict]:
    """Stored option rows priced with Black on the forward, both rights at every strike."""
    rate = op.bill_rate(BILL_YIELD)
    rows = []
    for expiry in expiries:
        years = (expiry - day).days / 365
        forward = spot * math.exp((rate - DIVIDEND_YIELD) * years)
        discount = math.exp(-rate * years)
        for strike in np.round(spot * np.arange(0.6, 1.41, 0.025), 2):
            k = math.log(strike / forward)
            sigma = vol(expiry) + SKEW * k + CURVE * k * k
            for right in ("C", "P"):
                price = op.black(forward, strike, years, discount, sigma, right == "C")
                key = f"{day}:{expiry}:{right}:{strike:.3f}"
                rows.append({"quote_key": key, "snapshot_date": day.isoformat(),
                             "fetched_at": f"{day}T22:30:00Z", "underlying": spot,
                             "expiry": expiry.isoformat(), "option_right": right,
                             "strike": float(strike), "bid": price * (1 - spread),
                             "ask": price * (1 + spread), "last": price, "volume": 10.0,
                             "open_interest": 100.0})
    return rows


def put_market(conn, ticker: str, sessions_from="2024-01-02", shares=True) -> pd.Series:
    """Option quotes, the bill rate, 8-Ks and, unless told not to, share prices with a
    planted move on each earnings day."""
    db.upsert(conn, db.OPTION_QUOTES, ticker, chain_rows(), NOW)
    days = pd.bdate_range("2018-01-02", DAY)
    db.upsert(conn, db.RATE_DAILY, source.RATE_SERIES, [
        {"trade_date": d.date().isoformat(), "open": BILL_YIELD, "high": BILL_YIELD,
         "low": BILL_YIELD, "close": BILL_YIELD, "volume": None, "adj_close": None}
        for d in days], NOW)
    releases = [{"accn": f"0000000000-{i:02d}", "filing_date": a[:10], "accepted_at": a,
                 "items": "2.02,9.01"} for i, a in enumerate(RELEASES)]
    # A trading update three weeks before one of the releases, with no exhibit.
    releases.append({"accn": "0000000000-99", "filing_date": "2026-04-13",
                     "accepted_at": "2026-04-13T20:05:00.000Z", "items": "2.02"})
    db.upsert(conn, db.EARNINGS, ticker, releases, NOW)
    if not shares:
        return None
    sessions = pd.bdate_range(sessions_from, DAY)
    rng = np.random.default_rng(3)
    returns = pd.Series(rng.normal(0, 0.01, len(sessions)), sessions)
    for accepted, move in zip(RELEASES, PLANTED, strict=True):
        day = pd.Timestamp(accepted[:10]) + pd.offsets.BDay(1)      # after the close
        returns[day] = move
    close = 40 * (1 + returns).cumprod()
    busy = {pd.Timestamp(a[:10]) + pd.offsets.BDay(1) for a in RELEASES}
    rows = [{"trade_date": d.date().isoformat(), "open": c, "high": c, "low": c,
             "close": c, "adj_close": c, "volume": 3e6 if d in busy else 1e6}
            for d, c in close.items()]
    db.upsert(conn, db.EQUITY_DAILY, ticker, rows, NOW)
    return returns


@pytest.fixture
def company(catalog):
    return catalog.companies[0]


@pytest.fixture
def market(conn, company):
    put_market(conn, company.ticker)
    return conn


# --- Black and the inputs -------------------------------------------------------------

def test_implied_vol_inverts_black():
    for call in (True, False):
        for vol in (0.08, 0.3, 1.2):
            price = op.black(100, 90, 0.5, 0.98, vol, call)
            assert op.implied_vol(price, 100, 90, 0.5, 0.98, call) == pytest.approx(
                vol, abs=1e-8)
    # Below intrinsic value, above the forward, or no price: no volatility.
    assert np.isnan(op.implied_vol(9.0, 100, 90, 0.5, 0.98, True))
    assert np.isnan(op.implied_vol(99.0, 100, 90, 0.5, 0.98, True))
    assert np.isnan(op.implied_vol(None, 100, 90, 0.5, 0.98, True))


def test_black_by_hand():
    # At the money, one year, 20% vol, no discounting: F (N(0.1) - N(-0.1)).
    assert op.black(100, 100, 1.0, 1.0, 0.2, True) == pytest.approx(7.965567, abs=1e-6)
    # In the money by 10, with discounting: 0.95 (110 N(d1) - 100 N(d2)).
    d1 = (math.log(1.1) + 0.5 * 0.3 ** 2 * 0.5) / (0.3 * math.sqrt(0.5))
    d2 = d1 - 0.3 * math.sqrt(0.5)
    assert op.black(110, 100, 0.5, 0.95, 0.3, True) == pytest.approx(
        0.95 * (110 * op.ncdf(d1) - 100 * op.ncdf(d2)))
    assert op.ncdf(0.1) == pytest.approx(0.539828, abs=1e-6)


def test_put_call_parity_in_black():
    call = op.black(100, 110, 0.25, 0.99, 0.4, True)
    put = op.black(100, 110, 0.25, 0.99, 0.4, False)
    assert call - put == pytest.approx(0.99 * (100 - 110))


def test_bill_rate_by_hand():
    # A 4% discount yield on a 91-day bill: price 0.98989; continuous 4.08%.
    price = 1 - 0.04 * 91 / 360
    assert op.bill_rate(4.0) == pytest.approx(-math.log(price) * 365 / 91)
    assert op.bill_rate(4.0) == pytest.approx(0.04076, abs=1e-5)


# --- one expiry -----------------------------------------------------------------------

def quotes_for(expiry, **kw) -> pd.DataFrame:
    frame = pd.DataFrame(chain_rows(expiries=[expiry], **kw))
    frame["expiry"] = pd.to_datetime(frame.expiry).dt.date
    return frame[["expiry", "option_right", "strike", "bid", "ask"]]


def test_forward_from_parity_prices_in_the_dividend():
    expiry = EXPIRIES[2]
    years = (expiry - DAY).days / 365
    rate = op.bill_rate(BILL_YIELD)
    forward = op.forward_price(quotes_for(expiry), SPOT, math.exp(-rate * years))
    assert forward == pytest.approx(SPOT * math.exp((rate - DIVIDEND_YIELD) * years))
    assert forward < SPOT * math.exp(rate * years)        # the dividend lowers it


def test_only_near_strikes_set_the_forward():
    expiry = EXPIRIES[2]
    years = (expiry - DAY).days / 365
    discount = math.exp(-op.bill_rate(BILL_YIELD) * years)
    quotes = quotes_for(expiry)
    true = op.forward_price(quotes, SPOT, discount)
    # Stale calls at every strike more than 10% away: they must not move the forward.
    far = (quotes.strike / SPOT - 1).abs() > op.NEAR
    calls = quotes.option_right == "C"
    stale = quotes.assign(bid=quotes.bid.where(~(far & calls), quotes.bid + 5),
                          ask=quotes.ask.where(~(far & calls), quotes.ask + 5))
    assert far.sum() > 2 * (~far).sum()
    assert op.forward_price(stale, SPOT, discount) == pytest.approx(true)


def test_a_wide_quote_counts_for_little():
    expiry = EXPIRIES[1]
    rate = op.bill_rate(BILL_YIELD)
    quotes = quotes_for(expiry)
    clean, _ = op.smile(quotes, SPOT, DAY, expiry, rate)
    # One out-of-the-money call near the money, quoted wide and far above its value.
    i = quotes[(quotes.option_right == "C") & (quotes.strike > clean.forward)].index[0]
    quotes.loc[i, ["bid", "ask"]] = [quotes.bid[i] * 0.5, quotes.ask[i] * 3.0]
    s, _ = op.smile(quotes, SPOT, DAY, expiry, rate)
    assert abs(s.atm - ORDINARY) < 0.002


def test_smile_recovers_the_vols_that_priced_it():
    expiry = EXPIRIES[1]
    s, why = op.smile(quotes_for(expiry), SPOT, DAY, expiry, op.bill_rate(BILL_YIELD))
    assert why == ""
    assert s.atm == pytest.approx(ORDINARY, abs=1e-6)
    # Only out-of-the-money options: puts below the forward, calls above.
    p = s.points
    assert (p[p.option_right == "P"].strike < s.forward).all()
    assert (p[p.option_right == "C"].strike >= s.forward).all()
    assert np.allclose(p.mid_vol, p.fitted_vol, atol=1e-6)
    assert (p.bid_vol < p.mid_vol).all() and (p.ask_vol > p.mid_vol).all()
    # 25-delta: d1 = +/-0.674 at the fitted vol, and puts dearer under negative skew.
    for vol, sign in ((s.put25, 1), (s.call25, -1)):
        k = op._delta_strike(np.poly1d([CURVE, SKEW, ORDINARY]), s.years, -1, 1,
                             sign * op.D1_25)
        assert vol == pytest.approx(ORDINARY + SKEW * k + CURVE * k * k, abs=1e-6)
    assert s.rr25 < 0 and s.put_skew > 0
    assert s.good


def test_expiries_that_cannot_be_read_are_left_out(monkeypatch):
    rate = op.bill_rate(BILL_YIELD)
    s, why = op.smile(quotes_for(DAY + timedelta(days=2)), SPOT, DAY,
                      DAY + timedelta(days=2), rate)
    assert s is None and "expires in 2" in why
    wide = quotes_for(EXPIRIES[0], spread=0.9)
    s, _ = op.smile(wide, SPOT, DAY, EXPIRIES[0], rate)
    assert not s.good
    monkeypatch.setattr(op, "MAX_HALF_SPREAD", s.half_spread - 0.001)
    s, why = op.smile(wide, SPOT, DAY, EXPIRIES[0], rate)
    assert s is None and "too wide" in why
    calls_only = quotes_for(EXPIRIES[1])
    s, why = op.smile(calls_only[calls_only.option_right == "C"], SPOT, DAY, EXPIRIES[1],
                      rate)
    assert s is None and "no forward" in why
    near = quotes_for(EXPIRIES[1])
    # Five strikes: enough for the at-the-money vol, but the 25-delta strikes lie beyond
    # them, and the smile is never extrapolated.
    s, _ = op.smile(near[(near.strike - SPOT).abs() <= 2.5], SPOT, DAY, EXPIRIES[1], rate)
    assert s.atm == pytest.approx(ORDINARY, abs=1e-3)
    assert np.isnan(s.put25) and np.isnan(s.call25)
    s, why = op.smile(near[(near.strike - SPOT).abs() <= 1.5], SPOT, DAY, EXPIRIES[1], rate)
    assert s is None and "usable quotes" in why


# --- the earnings move ----------------------------------------------------------------

def surface_smiles(**kw) -> list[op.Smile]:
    rate = op.bill_rate(BILL_YIELD)
    out = []
    for expiry in EXPIRIES:
        s, _ = op.smile(quotes_for(expiry, **kw), SPOT, DAY, expiry, rate)
        out.append(s)
    return out


def test_event_move_recovers_the_planted_move():
    e = op.event_move(surface_smiles(), NEXT)
    assert (e["pre_expiry"], e["post_expiry"]) == (EXPIRIES[1], EXPIRIES[2])
    assert e["event_sd"] == pytest.approx(EVENT_SD, abs=1e-5)
    assert e["expected_move"] == pytest.approx(EVENT_SD * math.sqrt(2 / math.pi), abs=1e-5)
    assert e["expected_move_low"] < e["expected_move"] < e["expected_move_high"]
    assert e["note"] == ""


def test_event_move_takes_the_first_expiry_after_earnings_however_quoted():
    smiles = surface_smiles()
    smiles[2].half_spread = 0.10           # wide, but later ones may hold more earnings
    smiles[1].half_spread = 0.10           # before: a tighter earlier expiry is preferred
    e = op.event_move(smiles, NEXT)
    assert (e["pre_expiry"], e["post_expiry"]) == (EXPIRIES[0], EXPIRIES[2])


def test_an_expiry_on_the_earnings_day_includes_it():
    # Results before the open on an expiry day: that expiry carries the move.
    smiles = surface_smiles()
    e = op.event_move(smiles, EXPIRIES[2])
    assert (e["pre_expiry"], e["post_expiry"]) == (EXPIRIES[1], EXPIRIES[2])
    s = op.Surface(DAY, SPOT, 0.04, smiles, [])
    assert op.term_frame(s, EXPIRIES[2]).spans_earnings.tolist() == [False, False, True,
                                                                      True]
    assert not op.term_frame(s, None).spans_earnings.any()


def test_no_earnings_premium_is_reported_not_invented():
    flat = surface_smiles(vol=lambda expiry: ORDINARY - 0.01 * (expiry >= NEXT))
    e = op.event_move(flat, NEXT)
    assert np.isnan(e["expected_move"]) and "no earnings premium" in e["note"]
    e = op.event_move(surface_smiles()[2:], NEXT)
    assert e["pre_expiry"] is None and "before earnings" in e["note"]


# --- past earnings --------------------------------------------------------------------

def test_reaction_day():
    sessions = pd.bdate_range("2026-01-01", "2026-03-31")
    ny = op.NEW_YORK

    def at(text):
        return pd.Timestamp(text, tz=ny)

    assert op.reaction_day(at("2026-02-23 16:05"), sessions) == pd.Timestamp("2026-02-24")
    assert op.reaction_day(at("2026-02-23 07:30"), sessions) == pd.Timestamp("2026-02-23")
    assert op.reaction_day(at("2026-02-23 11:00"), sessions) == pd.Timestamp("2026-02-23")
    assert op.reaction_day(at("2026-02-27 16:30"), sessions) == pd.Timestamp("2026-03-02")
    assert op.reaction_day(at("2026-02-28 09:00"), sessions) == pd.Timestamp("2026-03-02")
    assert op.reaction_day(at("2026-03-31 17:00"), sessions) is None


def test_main_releases_drop_the_trading_update(market, company):
    every = op.releases(market, company.ticker)
    assert every.accepted_at.dt.tz is not None
    main = op.main_releases(every)
    assert len(main) == len(RELEASES) and "0000000000-99" not in set(main.accn)
    # Without the exhibit to go on, the later filing of the quarter wins.
    bare = every.assign(exhibit=False)
    assert "0000000000-99" not in set(op.main_releases(bare).accn)
    # A filing after the release in the same quarter, with no press release attached,
    # does not displace it.
    db.upsert(market, db.EARNINGS, company.ticker, [
        {"accn": "late", "filing_date": "2026-06-01",
         "accepted_at": "2026-06-01T20:30:00.000Z", "items": "2.02"}], NOW)
    kept = op.main_releases(op.releases(market, company.ticker))
    assert "late" not in set(kept.accn) and len(kept) == len(RELEASES)


def test_earnings_moves_find_the_planted_moves(market, company):
    returns = op.share_returns(market, company.ticker)
    moves = op.earnings_moves(op.main_releases(op.releases(market, company.ticker)),
                              returns)
    assert moves.move.tolist() == pytest.approx(PLANTED)
    assert moves.volume_ratio.isna().all()             # no volume given
    volume = op.share_volume(market, company.ticker)
    moves = op.earnings_moves(op.main_releases(op.releases(market, company.ticker)),
                              returns, volume)
    assert moves.volume_ratio.tolist() == pytest.approx([3.0] * len(PLANTED))
    assert (moves.timing == "after the close").all()
    assert moves.reaction_day.iloc[0] == date(2025, 2, 25)
    first = moves.iloc[0]
    before = returns[returns.index < pd.Timestamp(first.reaction_day)].tail(60)
    assert first.normal_move == pytest.approx(before.abs().median())
    study = op.event_study(moves, returns)
    assert study.offset.tolist() == list(range(-10, 11))
    at_zero = study.set_index("offset").loc[0]
    assert at_zero.median_abs_move == pytest.approx(np.median(np.abs(PLANTED)))
    assert at_zero.events == len(PLANTED)


def test_next_release_is_a_year_on():
    frame = pd.DataFrame({"accepted_at": pd.to_datetime(RELEASES, utc=True).tz_convert(
        op.NEW_YORK), "filing_date": [a[:10] for a in RELEASES]})
    upcoming = op.next_release(frame, DAY)
    assert upcoming["release_date"] == date(2027, 2, 22)
    assert upcoming["reaction_day"] == NEXT and upcoming["timing"] == "after the close"
    assert upcoming["based_on"] == "2026-02-23"
    # A Friday release after the close: Monday's session reacts.
    friday = frame.assign(accepted_at=frame.accepted_at + pd.Timedelta(days=4))
    assert op.next_release(friday, DAY)["reaction_day"] == date(2027, 3, 1)
    assert op.next_release(frame.head(3), DAY) is None


# --- end to end -----------------------------------------------------------------------

def test_view_from_stored_data(market, company):
    v = op.analyse(market, company)
    assert v.surface.day == DAY and v.surface.spot == SPOT
    assert v.surface.rate == pytest.approx(op.bill_rate(BILL_YIELD))
    assert v.upcoming["reaction_day"] == NEXT
    assert v.event["expected_move"] == pytest.approx(EVENT_SD * math.sqrt(2 / math.pi),
                                                     abs=1e-5)
    assert v.term.spans_earnings.tolist() == [False, False, True, True]
    assert v.term.atm.tolist() == pytest.approx([atm_vol(x) for x in EXPIRIES], abs=1e-6)
    row = v.row()
    assert row["mean_past_move"] == pytest.approx(np.mean(np.abs(PLANTED)))
    assert row["implied_vs_past"] == pytest.approx(
        row["expected_move"] / np.mean(np.abs(PLANTED)))
    assert any(f["check"] == "trading updates" for f in v.findings)
    assert v.history.snapshot.tolist() == [DAY]
    assert v.history.front_atm.iloc[0] == pytest.approx(atm_vol(EXPIRIES[0]), abs=1e-6)
    assert v.history.expected_move.iloc[0] == pytest.approx(row["expected_move"])


def test_history_measures_each_snapshot_against_its_next_release(market, company):
    # A snapshot from before the August 2026 release, which came two days later than a
    # year earlier's: the snapshot is measured against the actual date, not the estimate.
    db.upsert(market, db.EARNINGS, company.ticker, [
        {"accn": "0000000000-06", "filing_date": "2026-08-05",
         "accepted_at": "2026-08-05T21:05:00.000Z", "items": "2.02,9.01"}], NOW)
    early = date(2026, 7, 1)
    rows = chain_rows(day=early, expiries=[date(2026, 7, 17), date(2026, 8, 21)],
                      vol=lambda x: atm_vol(x, event=date(2026, 8, 6), day=early))
    db.upsert(market, db.OPTION_QUOTES, company.ticker, rows, NOW)
    h = op.analyse(market, company).history
    assert h.snapshot.tolist() == [early, DAY]
    assert h.earnings_day.tolist() == [date(2026, 8, 6), NEXT]
    assert h.expected_move.tolist() == pytest.approx(
        [EVENT_SD * math.sqrt(2 / math.pi)] * 2, abs=1e-5)


def test_run_needs_quotes(conn, catalog):
    with pytest.raises(ValueError, match="No option quotes"):
        op.run(conn, catalog)


def test_options_command_writes_the_workbook(market, catalog, tmp_path, capsys):
    out = tmp_path / "options.xlsx"
    assert cli.cmd_options(market, catalog, type("Args", (), {"out": out})()) == 0
    printed = capsys.readouterr().out
    assert "Implied earnings move" in printed and "2027-02-23" in printed
    book = load_workbook(out)
    assert book.sheetnames == ["Notes", "Summary", "Term structure", "Smiles",
                               "Earnings moves", "Around earnings", "Snapshots",
                               "Data checks"]
    headers = [c.value for c in book["Summary"][1]]
    assert "Implied earnings move" in headers
    column = headers.index("Implied earnings move") + 1
    assert book["Summary"].cell(2, column).number_format == "0.0%"


def test_options_command_without_quotes(conn, catalog, capsys):
    assert cli.cmd_options(conn, catalog, type("Args", (), {"out": None})()) == 1
    assert "No option quotes" in capsys.readouterr().out


def test_report_labels_every_column(market, catalog):
    sheets = options_report.tables(op.run(market, catalog))
    for name, frame in sheets.items():
        missing = [c for c in frame.columns if c not in options_report.LABELS]
        assert not missing, (name, missing)


# --- ingestion ------------------------------------------------------------------------

def nasdaq(rows, last="LAST TRADE: $1,234.50 (AS OF DEC 10, 2026)"):
    return {"data": {"lastTrade": last, "table": {"rows": rows}}, "status": {}}


def row(strike, c_bid="1.00", c_ask="1.20", p_bid="--", p_ask="0.50"):
    return {"expirygroup": "", "strike": strike, "c_Bid": c_bid, "c_Ask": c_ask,
            "c_Last": "1.10", "c_Volume": "--", "c_Openinterest": "1,250", "p_Bid": p_bid,
            "p_Ask": p_ask, "p_Last": "--", "p_Volume": "3", "p_Openinterest": "40"}


def test_parse_chain():
    payload = nasdaq([{"expirygroup": "January 15, 2027"}, row("1,200.00"), row("1250"),
                      {"expirygroup": "March 19, 2027"}, row("1300")])
    now = datetime(2026, 12, 11, 22, 30, tzinfo=UTC)
    rows = source.parse(payload, "XOIL", now)
    assert len(rows) == 6
    first = rows[0]
    assert first["quote_key"] == "2026-12-11:2027-01-15:C:1200.000"
    assert (first["underlying"], first["strike"], first["bid"]) == (1234.5, 1200.0, 1.0)
    assert first["open_interest"] == 1250 and first["volume"] is None
    put = rows[1]
    assert put["option_right"] == "P" and put["bid"] is None and put["ask"] == 0.5
    assert rows[-1]["expiry"] == "2027-03-19"
    assert first["fetched_at"] == "2026-12-11T22:30:00Z"


def test_parse_chain_rejects_what_it_cannot_use():
    now = datetime(2026, 12, 11, 22, 30, tzinfo=UTC)
    with pytest.raises(ValueError, match="no option chain"):
        source.parse({"data": None, "status": {"bCodeMessage": "Symbol not found"}},
                     "XOIL", now)
    with pytest.raises(ValueError, match="no underlying price"):
        source.parse(nasdaq([{"expirygroup": "January 15, 2027"}, row("10")], last=""),
                     "XOIL", now)
    with pytest.raises(ValueError, match="without an expiry"):
        source.parse(nasdaq([row("10")]), "XOIL", now)
    with pytest.raises(ValueError, match="none with a bid and an ask"):
        source.parse(nasdaq([{"expirygroup": "January 15, 2027"},
                             row("10", c_bid="--", p_bid="--")]), "XOIL", now)


def test_snapshot_date():
    def utc(*args):
        return datetime(*args, tzinfo=UTC)

    assert source.snapshot_date(utc(2026, 12, 11, 22, 30)) == date(2026, 12, 11)  # Fri
    assert source.snapshot_date(utc(2026, 12, 11, 14, 0)) == date(2026, 12, 10)   # 9am NY
    assert source.snapshot_date(utc(2026, 12, 12, 18, 0)) == date(2026, 12, 11)   # Sat
    assert source.snapshot_date(utc(2026, 12, 14, 13, 0)) == date(2026, 12, 11)   # Mon 8am
    assert source.snapshot_date(utc(2026, 12, 12, 2, 0)) == date(2026, 12, 11)    # Fri 9pm


def test_storing_a_snapshot_twice_logs_no_revisions(conn):
    rows = chain_rows(expiries=EXPIRIES[:1])
    assert db.upsert(conn, db.OPTION_QUOTES, "XOIL", rows, NOW) == (len(rows), 0)
    later = [{**r, "bid": r["bid"] * 1.01} for r in rows]
    assert db.upsert(conn, db.OPTION_QUOTES, "XOIL", later, NOW) == (0, 0)
    assert conn.execute("SELECT count(*) FROM revisions").fetchone()[0] == 0
    stored = conn.execute("SELECT bid FROM option_quotes WHERE quote_key = ?",
                          (rows[0]["quote_key"],)).fetchone()[0]
    assert stored == pytest.approx(later[0]["bid"])


def submissions(cik=1, forms=("8-K", "8-K", "10-Q", "8-K"),
                items=("2.02,9.01", "5.07", "", "2.02")):
    n = len(forms)
    return {"cik": f"{cik:010d}", "filings": {"recent": {
        "form": list(forms), "accessionNumber": [f"a-{i}" for i in range(n)],
        "filingDate": [f"2026-0{i + 1}-15" for i in range(n)],
        "acceptanceDateTime": [f"2026-0{i + 1}-15T21:05:00.000Z" for i in range(n)],
        "items": list(items)}}}


def test_parse_releases(company):
    from dataclasses import replace

    c = replace(company, cik=1)
    rows = sec.parse_releases(submissions(), c)
    assert [r["accn"] for r in rows] == ["a-0", "a-3"]
    assert rows[0]["accepted_at"] == "2026-01-15T21:05:00.000Z"
    with pytest.raises(ValueError, match="expected CIK"):
        sec.parse_releases(submissions(cik=2), c)
    with pytest.raises(ValueError, match="no 8-K"):
        sec.parse_releases(submissions(items=("5.07", "5.07", "", "2.020")), c)


def test_refresh_jobs_for_options(monkeypatch):
    monkeypatch.delenv(sec.CONTACT_ENV, raising=False)
    catalog = load_catalog()
    made = [(d.table, e) for d, e, _ in runner.jobs(catalog, None, NOW)]
    assert made.count(("rate_bars", source.RATE_SERIES)) == 1
    for c in catalog.companies:
        assert ("option_quotes", c.ticker) in made and ("earnings_releases", c.ticker) in made
