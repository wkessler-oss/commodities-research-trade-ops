import sqlite3

import pandas as pd
import pytest
from openpyxl import load_workbook

from commodity_platform import cli
from commodity_platform.recon import check, engine, report, run
from commodity_platform.trading import contracts, simulate, statements

DAY = pd.Timestamp("2026-11-30")


def desk(**changes):
    row = {"alloc_id": "O1-A1", "counterparty": "BRK-A", "account_id": "ACC-ELS",
           "instrument": "CLF27", "side": "BUY", "quantity": 5.0, "price": 80.123456,
           "amount": 400617.28, "trade_date": "2026-11-30", "settle_date": "2026-12-01",
           "settle_status": "PENDING"}
    return {**row, **changes}


def cpty(**changes):
    row = {**desk(), "ext_ref": "R1", "client_ref": "O1-A1", "price": 80.1235,
           "received_utc": "2026-11-30T20:00:00Z"}
    row.pop("alloc_id")
    return {**row, **changes}


def recon(desk_rows, cpty_rows, spec=engine.BROKER):
    return engine.reconcile(pd.DataFrame(desk_rows), pd.DataFrame(cpty_rows), spec)


def categories(result):
    return sorted(result.breaks.category)


# --- matching and comparison ----------------------------------------------------------


def test_a_clean_match_ignores_price_rounding():
    result = recon([desk()], [cpty()])   # 80.123456 confirmed as 80.1235
    assert result.breaks.empty
    assert result.pairs.to_dict("records") == [{"alloc_id": "O1-A1", "ext_ref": "R1",
                                                "how": "reference"}]


@pytest.mark.parametrize("field, value, category", [
    ("price", 80.1335, "PRICE"),              # one tick off
    ("quantity", 6.0, "QUANTITY"),
    ("account_id", "ACC-MAC", "ACCOUNT"),
    ("side", "SELL", "SIDE"),
    ("instrument", "CLG27", "INSTRUMENT"),
    ("trade_date", "2026-12-01", "TRADE_DATE"),
    ("settle_date", "2026-12-02", "SETTLE_DATE"),
])
def test_each_field_difference_is_one_break(field, value, category):
    breaks = recon([desk()], [cpty(**{field: value})]).breaks
    assert list(breaks.category) == [category]
    row = breaks.iloc[0]
    assert (row.kind, row.alloc_id, row.ext_ref, row.field) == ("break", "O1-A1", "R1", field)
    assert row.cpty_value == str(value) or float(row.cpty_value) == value
    if field == "price":
        assert row.difference == pytest.approx(80.1335 - 80.123456)


def test_missing_unknown_and_duplicate_records():
    rows = [cpty(), cpty(ext_ref="R1-D", received_utc="2026-11-30T21:00:00Z"),
            cpty(ext_ref="X9", client_ref="XC-123456")]
    result = recon([desk(), desk(alloc_id="O1-A2")], rows)
    got = result.breaks.set_index("category")
    assert sorted(got.index) == ["DUPLICATE", "MISSING_AT_BROKER", "NOT_ON_BLOTTER"]
    # The earlier record is the match; the later one is the duplicate.
    assert result.pairs.ext_ref.tolist() == ["R1"]
    assert (got.loc["DUPLICATE", "ext_ref"], got.loc["DUPLICATE", "alloc_id"]) == ("R1-D",
                                                                                    "O1-A1")
    assert got.loc["MISSING_AT_BROKER", "alloc_id"] == "O1-A2"
    assert pd.isna(got.loc["NOT_ON_BLOTTER", "alloc_id"])


def test_a_record_without_reference_matches_on_economics():
    rows = [cpty(client_ref=None, price=80.2)]
    candidates = [desk(alloc_id="O1-A1", price=80.5), desk(alloc_id="O2-A1", price=80.21)]
    result = recon(candidates, rows)
    # Same economics, so the nearer price wins; the other trade is unconfirmed.
    assert result.pairs.to_dict("records") == [{"alloc_id": "O2-A1", "ext_ref": "R1",
                                                "how": "economics"}]
    assert categories(result) == ["MISSING_AT_BROKER", "PRICE"]


def test_matching_on_economics_is_one_to_one_and_exact_on_keys():
    rows = [cpty(client_ref=None), cpty(ext_ref="R2", client_ref=None)]
    assert categories(recon([desk()], rows)) == ["NOT_ON_BLOTTER"]
    # A different quantity is not the same trade.
    assert categories(recon([desk()], [cpty(client_ref="", quantity=6.0)])) == [
        "MISSING_AT_BROKER", "NOT_ON_BLOTTER"]
    # Nor is a reference already matched.
    assert categories(recon([desk()], [cpty(), cpty(ext_ref="R2", client_ref=None)])) == [
        "NOT_ON_BLOTTER"]


def test_custodian_amount_tolerance_and_status():
    base = dict(counterparty="CUS-A", instrument="USO", quantity=500.0, amount=40061.73)
    ok = recon([desk(**base)], [cpty(**{**base, "amount": 40061.735})], engine.CUSTODIAN)
    assert ok.breaks.empty
    bad = recon([desk(**base)], [cpty(**{**base, "amount": 40066.73,
                                         "settle_status": "SETTLED"})], engine.CUSTODIAN)
    assert categories(bad) == ["AMOUNT", "STATUS"]
    assert bad.breaks.set_index("category").loc["AMOUNT", "difference"] == pytest.approx(5.0)
    missing = recon([desk(**base)], [], engine.CUSTODIAN).breaks
    assert list(missing.category) == ["MISSING_AT_CUSTODIAN"]


def test_settlement_exceptions():
    trades = pd.DataFrame([
        desk(alloc_id="F", settle_status="FAILED"),
        desk(alloc_id="DUE", settle_date="2026-11-30"),
        desk(alloc_id="NOT_YET", settle_date="2026-12-01"),
        desk(alloc_id="DONE", settle_date="2026-11-27", settle_status="SETTLED"),
    ])
    out = engine.settlement_exceptions(trades, DAY)
    assert dict(zip(out.alloc_id, out.category, strict=True)) == {
        "F": "SETTLEMENT_FAIL", "DUE": "UNSETTLED_PAST_DUE"}
    assert (out.kind == "exception").all()


# --- breaks over time -----------------------------------------------------------------


def test_episodes_open_resolve_and_age():
    days = list(pd.bdate_range("2026-11-02", periods=6))
    one = {"source": "BROKER", "category": "PRICE", "alloc_id": "A", "ext_ref": "R",
           "counterparty": "BRK-A", "kind": "break", "trade_date": "2026-11-02"}
    rows = [{**one, "recon_date": days[i], "cpty_value": f"v{i}"} for i in (0, 1)]
    rows += [{**one, "alloc_id": "B", "recon_date": days[i]} for i in (2, 4, 5)]
    rows += [{**one, "alloc_id": None, "ext_ref": "U", "category": "NOT_ON_BLOTTER",
              "recon_date": days[5]}]
    eps = engine.episodes(pd.DataFrame(rows), days).set_index(["alloc_id", "opened_on"])
    a = eps.loc[("A", days[0])]
    assert (a.resolved_on, a.age_days, a.status, a.cpty_value) == (days[2], 2, "RESOLVED",
                                                                    "v1")
    # Reported again after a gap: a new break, still open, aged to the last day.
    b1, b2 = eps.loc[("B", days[2])], eps.loc[("B", days[4])]
    assert (b1.resolved_on, b1.age_days) == (days[3], 1)
    assert (b2.status, pd.isna(b2.resolved_on), b2.age_days) == ("OPEN", True, 1)
    u = eps[eps.ext_ref == "U"].iloc[0]
    assert (u.age_days, u.status) == (0, "OPEN")
    assert engine.episodes(pd.DataFrame(columns=[*engine.BREAK_COLUMNS, "recon_date"]),
                           days).empty


@pytest.mark.parametrize("age, label", [(0, "0-1 days"), (1, "0-1 days"), (2, "2-3 days"),
                                        (5, "4-5 days"), (6, "6-10 days"), (10, "6-10 days"),
                                        (11, "over 10 days"), (108, "over 10 days")])
def test_aging_buckets(age, label):
    assert report.bucket(pd.Series([age]))[0] == label


# --- simulated counterparty records ---------------------------------------------------

NOISY = simulate.Params(sessions=40, missing_confirm_rate=0.05, settle_fail_rate=0.15,
                        broker_error_rate=0.15, no_reference_rate=0.06, duplicate_rate=0.04,
                        unknown_trade_rate=0.2, custodian_error_rate=0.3)


@pytest.fixture
def noisy(desk_db, catalog):
    simulate.simulate(desk_db, catalog, NOISY)
    return desk_db


def test_records_are_versioned_without_gaps_or_overlaps(noisy):
    clock = noisy.execute("SELECT clock_utc FROM sim_runs").fetchone()[0]
    records = pd.read_sql("SELECT * FROM cpty_records ORDER BY source, ext_ref, version",
                          noisy)
    assert len(records) > 500 and (records.simulated == 1).all()
    assert (records.received_utc <= clock).all()
    for _, group in records.groupby(["source", "ext_ref"]):
        assert group.version.tolist() == list(range(1, len(group) + 1))
        assert group.superseded_utc.iloc[:-1].tolist() == group.received_utc.iloc[1:].tolist()
        assert pd.isna(group.superseded_utc.iloc[-1])
    # At any moment, at most one live version of each record.
    for at in ["2026-10-15T12:00:00Z", "2026-11-20T06:00:00Z", clock]:
        live = statements.as_received(records, at)
        assert not live.duplicated(["source", "ext_ref"]).any()
        assert (live.cancelled == 0).all() and (live.received_utc <= at).all()


def test_a_new_version_replaces_the_old_at_the_moment_it_arrives():
    t0, t1 = pd.Timestamp("2026-11-30T20:00:00Z"), pd.Timestamp("2026-12-02T13:00:00Z")
    base = {**dict.fromkeys(statements.RECORD_FIELDS), "quantity": 5.0, "price": 80.1235,
            "cancelled": 0}
    rows = statements._versions("BROKER", "BRK-A", "R1", base, t0,
                                [(t1, {"price": 80.13}), (t0, {"quantity": 6.0})], clock=t1)
    records = pd.DataFrame(rows, columns=["source", "counterparty", "ext_ref", "version",
                                          "received_utc", "superseded_utc",
                                          *statements.RECORD_FIELDS])
    # A change due on arrival is part of the first version, not a version of its own.
    assert records.version.tolist() == [1, 2] and records.quantity.tolist() == [6.0, 6.0]
    assert statements.as_received(records, "2026-12-02T12:59:59Z").price.tolist() == [80.1235]
    assert statements.as_received(records, "2026-12-02T13:00:00Z").price.tolist() == [80.13]
    cancelled = records.assign(cancelled=[0, 1])
    assert statements.as_received(cancelled, "2026-12-03T00:00:00Z").empty
    # Nothing after the clock.
    assert statements._versions("BROKER", "BRK-A", "R1", {}, t1, [], clock=t0) == []


def test_broker_records_follow_the_confirmations(noisy):
    trades = statements.desk_allocations(noisy)
    records = statements.load(noisy, "BROKER")
    first = records[records.version == 1].set_index("ext_ref")
    confirmed = trades.dropna(subset=["confirmed_utc"])
    assert set(confirmed.broker_ref) <= set(first.index)
    assert (first.loc[confirmed.broker_ref].received_utc.to_numpy()
            == confirmed.confirmed_utc.to_numpy()).all()
    errors = pd.read_sql("SELECT error FROM cpty_injections WHERE source = 'BROKER'",
                         noisy).error
    assert set(errors) == {*statements.BROKER_ERRORS, "NO_REFERENCE", "DUPLICATE",
                           "UNKNOWN_TRADE"}


def test_custodian_status_follows_the_ledger(noisy):
    trades = statements.desk_allocations(noisy).set_index("alloc_id")
    records = statements.load(noisy, "CUSTODIAN")
    hit = pd.read_sql("SELECT alloc_id FROM cpty_injections WHERE source = 'CUSTODIAN'",
                      noisy).alloc_id
    latest = records.drop_duplicates("ext_ref", keep="last").set_index("client_ref")
    clean = latest.drop(index=hit, errors="ignore")
    expected = trades.loc[clean.index].apply(
        lambda t: "SETTLED" if isinstance(t.settled_utc, str) else
        "FAILED" if isinstance(t.failed_utc, str) else "PENDING", axis=1)
    assert len(clean) > 50 and (clean.settle_status == expected).all()
    assert set(clean.settle_status) >= {"PENDING", "SETTLED"}
    assert "FAILED" in set(records.settle_status)   # failed, then settled late
    assert set(trades.loc[latest.index].method) == {"DVP"}


# --- the daily run, scored against the truth ------------------------------------------


@pytest.fixture
def result(noisy):
    return run.reconcile_all(noisy)


def test_engine_finds_every_injected_error_and_nothing_else(noisy, result):
    score = check.score(noisy, result.days, result.breaks)
    assert score.missed.sum() == 0 and score.unexplained.sum() == 0
    assert (score.found == score.expected).all()
    expected = {*check.EXPECTED.values(), "MISSING_AT_BROKER", "SETTLEMENT_FAIL",
                "UNSETTLED_PAST_DUE"}
    assert expected <= set(score.category)   # every kind of break occurred
    assert score.expected.sum() > 100


def test_the_score_notices_a_wrong_engine(noisy, result):
    # Drop one break and invent another: both must show up.
    breaks = result.breaks
    wrong = pd.concat([breaks.iloc[1:], breaks.iloc[[0]].assign(category="PRICE",
                                                                alloc_id="X")])
    score = check.score(noisy, result.days, wrong)
    assert (score.missed.sum(), score.unexplained.sum()) == (1, 1)
    # Stored results, with dates as text, score the same as the run's own.
    s = run.stored(noisy)
    stored = check.score(noisy, sorted(set(s["daily"].recon_date)), s["breaks"])
    assert stored.equals(check.score(noisy, result.days, result.breaks))


def test_recon_days_and_cutoffs(noisy, result):
    clock = pd.Timestamp(noisy.execute("SELECT clock_utc FROM sim_runs").fetchone()[0])
    days = result.days
    assert run.cutoff(days[-1]) <= clock < run.cutoff(days[-1] + pd.offsets.BDay())
    # Settlement days and every day the desk traded, nothing else.
    traded = set(pd.to_datetime(statements.desk_allocations(noisy).trade_date))
    settlement = set(contracts.settlement_days(days[0], days[-1]))
    assert set(days) == {d for d in traded | settlement if d <= days[-1]}
    assert all(d.weekday() < 5 for d in days)
    assert run.cutoff(pd.Timestamp("2026-11-27")) == pd.Timestamp("2026-11-28T06:00:00Z")


def test_stored_results_add_up(noisy, result, catalog):
    s = run.stored(noisy)
    breaks, daily, trades = s["breaks"], s["daily"], s["trades"]
    assert len(breaks) == len(result.breaks) and breaks.break_id.is_unique
    assert daily.opened.sum() == len(breaks)
    assert daily.resolved.sum() == (breaks.status == "RESOLVED").sum()
    last = daily[daily.recon_date == daily.recon_date.max()].set_index("source")
    open_ = breaks[breaks.status == "OPEN"].groupby(["source", "kind"]).size()
    assert last.loc["BROKER", "open_breaks"] == open_.get(("BROKER", "break"), 0)
    assert last.loc["CUSTODIAN", "open_exceptions"] == open_.get(("CUSTODIAN", "exception"))
    assert daily.groupby("source").new_trades.sum().to_dict() == \
        trades.groupby("source").size().to_dict()
    # Clean first time means no break on the trade's first recon day, though it may
    # break later (a late status report, say).
    first = trades.set_index(["source", "alloc_id"]).first_recon
    broke = result.daily_breaks.query("kind == 'break'").dropna(subset=["alloc_id"])
    on_first = {(r.source, r.alloc_id) for r in broke.itertuples()
                if first[(r.source, r.alloc_id)] == r.recon_date.date().isoformat()}
    assert (trades.clean_first_time == [int((k, a) not in on_first) for k, a in
                                        zip(trades.source, trades.alloc_id, strict=True)]).all()
    assert ((trades.clean_first_time == 1) & (trades.ever_broken == 1)).any()
    assert ((trades.clean_first_time == 0) & (trades.ever_broken == 0)).sum() == 0
    # Rerunning the simulation clears results that no longer match its trades.
    simulate.simulate(noisy, catalog, simulate.Params(sessions=5))
    assert run.stored(noisy) is None


def test_no_recon_day_before_the_first_cutoff(desk_db, catalog):
    simulate.simulate(desk_db, catalog, simulate.Params(sessions=1),
                      clock=pd.Timestamp("2026-11-30T23:00:00Z"))
    with pytest.raises(ValueError, match="no recon day"):
        run.reconcile_all(desk_db)


# --- report ---------------------------------------------------------------------------


def test_report_tables(noisy, result):
    s = run.stored(noisy)
    t = report.tables(s, check.score(noisy, result.days, result.breaks))
    summary = t["Summary"].set_index("source")
    trades = s["trades"]
    for source, group in trades.groupby("source"):
        assert summary.loc[source, "trades"] == len(group)
        assert summary.loc[source, "clean_first_time"] == pytest.approx(
            group.clean_first_time.mean())
        assert summary.loc[source, "trades_with_break"] == pytest.approx(
            group.ever_broken.mean())
    open_ = s["breaks"][s["breaks"].status == "OPEN"]
    assert t["Aging (open)"].total.sum() == len(open_) == len(t["Open items"])
    assert t["Open items"].age_days.is_monotonic_decreasing
    by_cpty = t["By counterparty"]
    assert set(by_cpty[by_cpty.source == "BROKER"].counterparty) == {"BRK-A", "BRK-B",
                                                                       "BRK-C"}
    raised = s["breaks"][s["breaks"].kind == "break"].groupby("source").size()
    assert (by_cpty.groupby("source")[["missing", "data_breaks"]].sum().sum(axis=1)
            == raised).all()
    assert t["Monthly"].first_recon_break_rate.between(0, 1).all()


def test_workbook(noisy, result, tmp_path):
    s = run.stored(noisy)
    path = report.to_excel(report.tables(s, check.score(noisy, result.days, result.breaks)),
                           report.notes(s, pd.Timestamp("2026-12-01T00:00:00Z")),
                           tmp_path / "recon.xlsx")
    book = load_workbook(path)
    assert book.sheetnames[:3] == ["Notes", "Summary", "By category"]
    assert "Engine check" in book.sheetnames
    assert book["Notes"]["A2"].value == "SIMULATED"
    summary = book["Summary"]
    assert summary["C1"].value == "Clean on first recon"
    assert summary["C2"].number_format == "0.0%"
    items = book["Open items"]
    ages = [row[13].value for row in items.iter_rows(min_row=2)]
    fills = [row[0].fill.fgColor.rgb for row in items.iter_rows(min_row=2)]
    assert any(a > report.STALE_AFTER for a in ages)
    for age, fill in zip(ages, fills, strict=True):
        assert (fill == "00FDE2E1") == (age > report.STALE_AFTER)


def test_cli(desk_db, tmp_path, monkeypatch, capsys):
    path = tmp_path / "platform.db"
    disk = sqlite3.connect(path)
    desk_db.backup(disk)
    disk.close()
    monkeypatch.setenv("COMMODITY_DB", str(path))
    assert cli.main(["reconcile"]) == 1   # nothing simulated yet
    assert cli.main(["simulate"]) == 0
    out_file = tmp_path / "recon.xlsx"
    assert cli.main(["reconcile", "--out", str(out_file)]) == 0
    out = capsys.readouterr().out
    assert "SIMULATED TRADES" in out and "Oldest open items" in out
    assert ", 0 missed, 0 without cause" in out
    assert out_file.exists()
