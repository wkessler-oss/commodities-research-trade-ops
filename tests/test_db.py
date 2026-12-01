from datetime import UTC, date, datetime

import pytest

from commodity_platform import db, queries

T1 = datetime(2026, 1, 5, tzinfo=UTC)
T2 = datetime(2026, 1, 12, tzinfo=UTC)


def obs(*pairs):
    return [{"period_end": p, "value": v} for p, v in pairs]


def bar(day, close, adj=None, volume=100.0):
    return {"trade_date": day, "open": close, "high": close, "low": close, "close": close,
            "volume": volume, "adj_close": adj}


def test_repeat_load_changes_nothing(conn):
    rows = obs(("2026-01-02", 1.0), ("2026-01-09", 2.0))
    assert db.upsert(conn, db.OBSERVATIONS, "WCESTUS1", rows, T1) == (2, 0)
    assert db.upsert(conn, db.OBSERVATIONS, "WCESTUS1", rows, T2) == (0, 0)
    assert conn.execute("SELECT count(*) FROM revisions").fetchone()[0] == 0


def test_revision_keeps_old_value_and_first_seen(conn):
    db.upsert(conn, db.OBSERVATIONS, "WCESTUS1", obs(("2026-01-02", 1.0)), T1)
    assert db.upsert(conn, db.OBSERVATIONS, "WCESTUS1", obs(("2026-01-02", 1.5)), T2) == (0, 1)
    rev = conn.execute("SELECT * FROM revisions").fetchone()
    assert (rev["entity"], rev["old_value"], rev["new_value"]) == ("WCESTUS1", 1.0, 1.5)
    row = conn.execute("SELECT * FROM observations").fetchone()
    assert row["value"] == 1.5
    assert row["first_seen_at"] == db.stamp(T1)
    assert row["updated_at"] == db.stamp(T2)


def test_adjusted_close_updates_without_a_revision_entry(conn):
    db.upsert(conn, db.DAILY, "XLE", [bar("2026-01-02", 50.0, adj=49.0)], T1)
    assert db.upsert(conn, db.DAILY, "XLE", [bar("2026-01-02", 50.0, adj=48.5)], T2) == (0, 0)
    assert conn.execute("SELECT adj_close FROM daily_bars").fetchone()[0] == 48.5
    assert conn.execute("SELECT count(*) FROM revisions").fetchone()[0] == 0


def test_value_becoming_null_is_a_revision(conn):
    db.upsert(conn, db.DAILY, "XLE", [bar("2026-01-02", 50.0)], T1)
    assert db.upsert(conn, db.DAILY, "XLE", [bar("2026-01-02", 50.0, volume=None)], T2) == (0, 1)


def test_truncated_history_is_rejected_and_nothing_changes(conn):
    full = obs(*[(f"2026-01-{d:02}", float(d)) for d in range(1, 21)])
    db.upsert(conn, db.OBSERVATIONS, "RWTC", full, T1)
    with pytest.raises(db.TruncatedResponse):
        db.upsert(conn, db.OBSERVATIONS, "RWTC", obs(("2026-01-01", 99.0)), T2)
    assert conn.execute("SELECT max(value) FROM observations").fetchone()[0] == 20.0


def test_failed_load_rolls_back_completely(conn):
    rows = obs(("2026-01-02", 1.0), ("2026-01-09", None))  # value is NOT NULL
    with pytest.raises(Exception, match="NOT NULL"):
        db.upsert(conn, db.OBSERVATIONS, "WCESTUS1", rows, T1)
    assert conn.execute("SELECT count(*) FROM observations").fetchone()[0] == 0


def test_unknown_series_is_rejected(conn):
    with pytest.raises(Exception, match="FOREIGN KEY"):
        db.upsert(conn, db.OBSERVATIONS, "NOPE", obs(("2026-01-02", 1.0)), T1)


def test_as_of_hides_unpublished_periods(conn):
    # WCESTUS1 has a 6-day lag: 2 Jan is usable from 8 Jan, 9 Jan from 15 Jan.
    db.upsert(conn, db.OBSERVATIONS, "WCESTUS1",
              obs(("2026-01-02", 1.0), ("2026-01-09", 2.0)), T1)
    assert len(queries.series(conn, "WCESTUS1", date(2026, 1, 7))) == 0
    assert list(queries.series(conn, "WCESTUS1", date(2026, 1, 8))) == [1.0]
    assert list(queries.series(conn, "WCESTUS1", date(2026, 1, 14))) == [1.0]
    assert list(queries.series(conn, "WCESTUS1", date(2026, 1, 15))) == [1.0, 2.0]
    assert len(queries.series(conn, "WCESTUS1")) == 2
