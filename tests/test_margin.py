import math
import sqlite3
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import put_bars
from openpyxl import load_workbook

from commodity_platform import cli
from commodity_platform.margin import ledger as lg
from commodity_platform.margin import rates as rt
from commodity_platform.margin import report
from commodity_platform.margin import run as mr
from commodity_platform.margin import statement as st
from commodity_platform.recon import engine
from commodity_platform.risk import book as bk
from commodity_platform.risk import limits as lim
from commodity_platform.trading import simulate

# As in test_risk.py: the test prices put some ordinary orders over the order value limit.
DESK_LIMITS = replace(lim.load(), max_order_notional=1e9)
CLEAN = dict(fcm_error_rate=0.0, fcm_unknown_rate=0.0, fcm_rate_lag_rate=0.0)
NOISY = dict(fcm_error_rate=0.3, fcm_unknown_rate=0.3, fcm_rate_lag_rate=1.0)


def simulated(conn, catalog, **params):
    simulate.simulate(conn, catalog, simulate.Params(sessions=40, **params),
                      limits=DESK_LIMITS)
    return conn


# --- rates ----------------------------------------------------------------------------


def test_two_session_moves_compound_and_skip_rolls():
    r = pd.Series([0.1, 0.1, np.nan, 0.2, -0.5])
    moves = rt.two_session_moves(r)
    assert np.isnan(moves[0]) and moves[1] == pytest.approx(0.21)
    assert np.isnan(moves[2]) and np.isnan(moves[3])          # a roll on either session
    assert moves[4] == pytest.approx(1.2 * 0.5 - 1)


def test_review_days_are_the_first_session_of_each_month():
    sessions = pd.to_datetime(["2026-06-30", "2026-07-02", "2026-07-03", "2026-08-03"])
    assert list(rt.review_days(sessions)) == list(pd.to_datetime(
        ["2026-06-30", "2026-07-02", "2026-08-03"]))


def test_estimate_is_the_99th_percentile_move_at_the_last_price_rounded_up():
    days = pd.bdate_range("2025-01-01", periods=301)
    moves = pd.Series(np.linspace(-0.1, 0.1, 301), days)
    close = pd.Series(80.0, days, name="CL")
    close.iloc[-2] = 90.0
    price, move, margin = rt.estimate(moves, close, 1000, days[-1])
    past = moves.iloc[-251:-1]               # the 250 before the review day
    assert price == 90.0
    assert move == pytest.approx(np.quantile(past.abs(), 0.99))
    assert margin == math.ceil(move * 90 * 1000 / 100) * 100 and margin % 100 == 0
    with pytest.raises(ValueError, match="need"):
        rt.estimate(moves, close, 1000, days[100])


def test_a_rate_uses_only_prices_before_its_review(seeded, catalog, instruments):
    first, last = pd.Timestamp("2026-09-01"), pd.Timestamp("2026-11-30")
    before = rt.schedule(seeded, catalog, first, last)
    assert set(before.symbol) == {"CL", "BZ", "NG", "HO"}
    cl = before[before.symbol == "CL"]
    assert list(cl.effective_from) == list(pd.to_datetime(
        ["2026-09-01", "2026-10-01", "2026-11-02"]))
    # A jump on the November review day changes no rate; one the day before changes
    # November's only.
    bars = rt.queries.daily_bars(seeded, "CL").close
    put_bars(seeded, "CL", bars.where(bars.index != "2026-11-02", bars * 1.5))
    assert rt.schedule(seeded, catalog, first, last).equals(before)
    put_bars(seeded, "CL", bars.where(bars.index != "2026-10-30", bars * 1.5))
    after = rt.schedule(seeded, catalog, first, last)
    changed = after.initial_margin != before.initial_margin
    assert list(after[changed].effective_from.astype(str)) == ["2026-11-02"]


def test_rate_in_force_and_the_one_before():
    rates = pd.DataFrame({"symbol": ["CL", "CL", "NG"],
                          "effective_from": pd.to_datetime(["2026-10-01", "2026-11-02",
                                                            "2026-10-01"]),
                          "initial_margin": [5000.0, 6000.0, 3000.0]})
    symbols = pd.Series(["CL", "CL", "CL", "NG"])
    days = pd.Series(pd.to_datetime(["2026-10-15", "2026-11-02", "2026-09-30",
                                     "2026-11-02"]))
    now = rt.in_force(rates, symbols, days)
    assert now[:2].tolist() == [5000, 6000] and np.isnan(now[2]) and now[3] == 3000
    before = rt.in_force(rates, symbols, days, previous=True)
    assert before[1] == 5000 and np.isnan(before[0]) and np.isnan(before[3])


# --- the desk's own figures -----------------------------------------------------------


@pytest.fixture(scope="module")
def clean_desk(tmp_path_factory):
    """A simulated desk whose clearing broker makes no mistakes."""
    from conftest import _stream, put_hourly, seed

    from commodity_platform import db
    from commodity_platform.config import load_catalog

    catalog = load_catalog()
    conn = db.connect(tmp_path_factory.mktemp("margin") / "clean.db")
    db.init(conn, catalog)
    seed(conn, catalog)
    for i in catalog.instruments:
        put_hourly(conn, i.symbol, "2026-10-01", "2026-11-30", i.asset_class == "etf",
                   _stream(3, i.symbol))
    simulated(conn, catalog, **CLEAN)
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def ledger(clean_desk):
    from commodity_platform.config import load_catalog
    return lg.build(clean_desk, load_catalog())


def test_variation_margin_adds_up_to_the_futures_pnl(clean_desk, ledger):
    from commodity_platform.config import load_catalog
    book = bk.build(clean_desk, load_catalog())
    total = ledger.lines.variation_margin.sum()
    # Each line is rounded to the cent.
    assert total == pytest.approx(lg.futures_pnl(book), abs=0.005 * len(ledger.lines))
    assert set(ledger.lines.contract) <= set(book.trades.contract.dropna())


def test_initial_margin_is_open_contracts_times_the_rate(ledger):
    lines = ledger.lines
    rate = rt.in_force(ledger.rates, lines.symbol, lines.date)
    assert (rate > 0).all()
    assert np.allclose(lines.initial_margin, (lines.quantity.abs() * rate).round(2))
    assert lines.line_ref.is_unique
    assert lines.line_ref.iloc[0] == lg.line_ref(lines.date.iloc[0], lines.account_id.iloc[0],
                                                 lines.contract.iloc[0])


def test_calls_are_the_change_in_initial_margin_less_variation_margin(ledger):
    a = ledger.accounts
    assert np.allclose(a.call, a.im_change - a.variation_margin)
    for _, g in a.groupby("account_id"):
        # Over the whole run, the calls add up to the margin held at the end less the
        # variation margin received.
        assert g.call.sum() == pytest.approx(g.initial_margin.iloc[-1]
                                             - g.variation_margin.sum(), abs=0.01 * len(g))
    assert len(a) == len(ledger.days) * a.account_id.nunique()


def test_an_account_that_closes_out_gets_its_margin_back():
    days = pd.to_datetime(["2026-11-02", "2026-11-03", "2026-11-04"])
    lines = pd.DataFrame({"date": days[:2], "account_id": "A",
                          "variation_margin": [100.0, -50.0],
                          "initial_margin": [6000.0, 4000.0]})
    a = lg.accounts_from_lines(lines, days, ["A", "B"]).set_index(["date", "account_id"])
    assert a.loc[(days[0], "A")].call == 6000 - 100
    assert a.loc[(days[1], "A")].call == -2000 + 50
    assert a.loc[(days[2], "A")].im_change == -4000            # closed: all released
    assert (a.xs("B", level="account_id").call == 0).all()


def test_wrong_lines_move_cash_as_the_formulas_say():
    line = pd.Series({"quantity": 5.0, "settle_price": 80.0, "variation_margin": 2500.0})
    wrong = lg.wrong_settlement(line, 79.5, 1000)
    assert wrong == {"settle_price": 79.5, "variation_margin": 0.0}
    # Bought 2 at 79.0 today: without that trade the position is 3 and the day's P&L on
    # it (2 × (80 − 79) × 1000) is gone.
    missing = lg.without_trade(line, 2.0, 79.0, 1000, 6000.0)
    assert missing == {"quantity": 3.0, "variation_margin": 500.0, "initial_margin": 18000.0}


def test_next_month():
    assert lg.next_month("CLZ26", "CL") == "CLF27"
    assert lg.next_month("NGH27", "NG") == "NGJ27"


# --- the clearing broker's statement and its reconciliation ---------------------------


def test_a_clean_statement_reconciles_without_a_break(clean_desk, catalog):
    result = mr.run(clean_desk, catalog)
    assert result.breaks.empty and result.score.empty
    assert (result.calls.difference == 0).all()
    records = st.load(clean_desk)
    assert len(records) == len(result.ledger.lines[result.ledger.lines.date
                                                   <= result.days[-1]])
    assert (records.version == 1).all()
    # Each statement arrives overnight, before the next morning's cutoff.
    received = pd.to_datetime(records.received_utc)
    statement = pd.to_datetime(records.statement_date).dt.tz_localize("UTC")
    assert ((received - statement) < pd.Timedelta(hours=30)).all()
    assert ((received - statement) >= st.ARRIVAL).all()


@pytest.fixture(scope="module")
def noisy(tmp_path_factory):
    """A desk whose clearing broker errs often: every kind of error appears."""
    from conftest import _stream, put_hourly, seed

    from commodity_platform import db
    from commodity_platform.config import load_catalog

    catalog = load_catalog()
    conn = db.connect(tmp_path_factory.mktemp("margin") / "noisy.db")
    db.init(conn, catalog)
    seed(conn, catalog)
    for i in catalog.instruments:
        put_hourly(conn, i.symbol, "2026-10-01", "2026-11-30", i.asset_class == "etf",
                   _stream(3, i.symbol))
    simulated(conn, catalog, **NOISY)
    yield conn, mr.run(conn, catalog)
    conn.close()


def test_every_injected_error_is_found_on_the_right_days(noisy):
    conn, result = noisy
    errors = set(pd.read_sql("SELECT error FROM fcm_injections", conn).error)
    assert errors == {"SETTLE_PRICE", "GIVE_UP", "RATE", "MISSING", "UNKNOWN_POSITION"}
    score = result.score.set_index("category")
    assert set(score.index) == {"QUANTITY", "SETTLE_PRICE", "VARIATION_MARGIN",
                                "INITIAL_MARGIN", "MISSING_AT_FCM", "NOT_ON_BLOTTER"}
    assert score.missed.sum() == 0 and score.unexplained.sum() == 0
    assert (score.found == score.expected).all()
    assert (result.breaks.status == "RESOLVED").any()


def test_corrections_restore_the_desk_figures(noisy):
    conn, result = noisy
    records = st.load(conn)
    latest = records.sort_values("version").drop_duplicates("ext_ref", keep="last")
    inj = pd.read_sql("SELECT * FROM fcm_injections WHERE corrected_utc IS NOT NULL "
                      "AND field IS NOT NULL", conn)
    lines = result.ledger.lines.set_index("line_ref")
    fixed = latest.set_index("ext_ref").loc[inj.ext_ref]
    for field in ("quantity", "settle_price", "variation_margin", "initial_margin"):
        assert np.allclose(fixed[field].to_numpy(),
                           lines.loc[fixed.client_ref, field].to_numpy())
    withdrawn = pd.read_sql("SELECT ext_ref FROM fcm_injections WHERE error = "
                            "'UNKNOWN_POSITION' AND corrected_utc IS NOT NULL", conn)
    assert (latest.set_index("ext_ref").loc[withdrawn.ext_ref].cancelled == 1).all()


def test_calls_disagree_only_while_a_break_is_open(noisy):
    _, result = noisy
    c = result.calls
    disputed = sorted(set(pd.to_datetime(c[c.difference.abs() > report.DISPUTE].date)))
    assert disputed
    b = result.breaks
    opened = pd.to_datetime(b.opened_on)
    resolved = pd.to_datetime(b.resolved_on.fillna("2100-01-01"))
    for day in disputed:
        assert ((opened <= day) & (day < resolved)).any(), day


def test_the_engine_on_a_handful_of_lines():
    def line(ref, **values):
        row = {"alloc_id": ref, "line_ref": ref, "client_ref": ref, "ext_ref": f"X-{ref}",
               "counterparty": lg.CLEARER, "trade_date": "2026-11-02", "account_id": "A",
               "instrument": ref, "quantity": 5.0, "settle_price": 80.0,
               "variation_margin": 100.0, "initial_margin": 6000.0,
               "received_utc": "2026-11-03T02:00:00Z"}
        return {**row, **values}

    desk = pd.DataFrame([line("L1"), line("L2"), line("L3")])
    theirs = pd.DataFrame([line("L1", variation_margin=100.01),   # within a cent
                           line("L2", settle_price=79.0, variation_margin=-4900.0),
                           line("L9")])
    found = engine.reconcile(desk, theirs, st.SPEC).breaks
    assert sorted(zip(found.category, found.alloc_id.fillna(""), strict=True)) == [
        ("MISSING_AT_FCM", "L3"), ("NOT_ON_BLOTTER", ""), ("SETTLE_PRICE", "L2"),
        ("VARIATION_MARGIN", "L2")]


def test_statements_are_reproducible_and_replaced_on_each_run(clean_desk, catalog):
    first = st.load(clean_desk).drop(columns="record_id")
    simulated(clean_desk, catalog, **CLEAN)
    assert first.equals(st.load(clean_desk).drop(columns="record_id"))
    # A new simulation clears the last margin run, which goes with the trades it covered.
    assert mr.stored(clean_desk) is None


# --- storage, workbook and command line -----------------------------------------------


def test_stored_run_and_workbook(noisy, tmp_path):
    conn, result = noisy
    stored = mr.stored(conn)
    assert len(stored["breaks"]) == len(result.breaks)
    assert stored["calls"].shape[0] == result.calls.shape[0]
    assert set(stored["rates"].symbol) == {"CL", "BZ", "NG", "HO"}
    sheets = report.tables(stored, result.score)
    summary = sheets["Summary"].set_index("account_id")
    assert summary.loc["Desk", "initial_margin"] == pytest.approx(
        summary.drop("Desk").initial_margin.sum())
    path = report.to_excel(sheets, report.notes(stored, {"run_id": 1, "seed": 7},
                                                pd.Timestamp("2026-12-01T18:00Z")),
                           tmp_path / "margin.xlsx")
    book = load_workbook(path)
    assert book.sheetnames == ["Notes", "Summary", "Desk by day", "Disputed calls", "Calls",
                               "Breaks by category", "Open breaks", "All breaks",
                               "Lines (last date)", "Margin rates", "Engine check"]
    assert book["Notes"]["A2"].value == "SIMULATED"
    assert "not the exchange's" in book["Notes"]["B2"].value


def test_cli_margin(noisy, monkeypatch, tmp_path, capsys):
    conn, _ = noisy
    path = tmp_path / "platform.db"
    disk = sqlite3.connect(path)
    conn.backup(disk)
    disk.close()
    monkeypatch.setenv("COMMODITY_DB", str(path))
    out = tmp_path / "margin.xlsx"
    assert cli.main(["margin", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "SIMULATED TRADES" in text and "estimates, not the exchange's" in text
    assert "Breaks by category" in text and "0 missed, 0 without cause" in text
    assert out.exists()


def test_cli_margin_needs_a_simulation(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("COMMODITY_DB", str(tmp_path / "empty.db"))
    assert cli.main(["margin"]) == 1
    assert "Run `cplat simulate`" in capsys.readouterr().out


def test_injected_errors_are_corrected_later_and_strays_are_not_desk_lines(noisy):
    conn, result = noisy
    inj = pd.read_sql("SELECT * FROM fcm_injections", conn)
    fixed = inj.dropna(subset=["corrected_utc"])
    # A correction comes at least a settlement day after the error, so each one is seen.
    assert (pd.to_datetime(fixed.corrected_utc) - pd.to_datetime(fixed.injected_utc)
            > pd.Timedelta(hours=12)).all()
    strays = inj[inj.error == "UNKNOWN_POSITION"]
    assert len(strays) and not set(strays.injected_value) & set(result.ledger.lines.line_ref)


def test_the_score_counts_misses_and_breaks_without_cause(noisy):
    conn, result = noisy
    b = result.breaks
    fake = b.iloc[[0]].assign(alloc_id="2026-11-02|ACC-X|CLZ26", ext_ref="X")
    score = mr.score(conn, result.days, pd.concat([b.iloc[2:], fake]))
    assert score.missed.sum() == 2 and score.unexplained.sum() == 1
    assert score.found.sum() == len(b) - 2


def test_call_difference_and_the_summary(noisy):
    _, result = noisy
    c = result.calls
    assert np.allclose(c.difference, (c.fcm_call - c.call).round(2))
    sheets = report.tables(mr.stored(noisy[0]), result.score)
    summary = sheets["Summary"].set_index("account_id")
    desk = c.groupby("date")[["initial_margin", "difference"]].sum()
    assert summary.loc["Desk", "peak_initial_margin"] == desk.initial_margin.max()
    assert summary.loc["Desk", "disputed_days"] == (desk.difference.abs() > 0.01).sum()
    for account, g in c.groupby("account_id"):
        assert summary.loc[account, "disputed_days"] == (g.difference.abs() > 0.01).sum()
    assert (c.difference < -0.01).any() and (c.difference > 0.01).any()
    assert len(sheets["Disputed calls"]) == (c.difference.abs() > 0.01).sum()


def test_a_stray_position_never_lands_on_a_contract_the_account_holds():
    day = pd.Timestamp("2026-11-18")
    marks = pd.DataFrame({"CL": [80.0, 81.0]}, index=[day - pd.Timedelta(days=1), day])
    led = lg.Ledger(pd.DatetimeIndex([day]), pd.DataFrame(), pd.DataFrame(),
                    pd.DataFrame({"account_id": ["A"]}), pd.DataFrame(), marks, {"CL": 1000})
    todays = pd.DataFrame({"account_id": ["A", "A"], "contract": ["CLZ26", "CLF27"],
                           "symbol": "CL", "settle_price": 81.0, "quantity": [1.0, 1.0],
                           "rate": 6000.0})
    found = []

    def inject(*args):
        found.append(args)

    clock = pd.Timestamp("2026-12-01T00:00Z")
    rows = []
    for seed_value in range(20):
        rows += st._unknown(np.random.default_rng(seed_value), led, todays, day,
                            pd.Timestamp("2026-11-19T02:00Z"), clock, inject)
    # The account holds CLZ26 and CLF27: a stray in CLF27 (after CLZ26) is never made,
    # one in CLG27 (after CLF27) is.
    contracts = {r[6 + st.FIELDS.index("contract")] for r in rows}   # after 6 columns
    assert contracts == {"CLG27"} and len(found) == len({r[2] for r in rows})
