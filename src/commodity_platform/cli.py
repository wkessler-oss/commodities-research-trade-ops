"""Command line: cplat refresh | check | status."""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from . import db, quality
from .config import db_path, load_catalog
from .ingestion.runner import refresh


def cmd_refresh(conn, catalog) -> int:
    failed = 0
    for r in refresh(conn, catalog):
        if r.error:
            failed += 1
            print(f"FAILED {r.dataset:13} {r.entity:22} {r.error}", file=sys.stderr)
        else:
            print(f"ok     {r.dataset:13} {r.entity:22} fetched {r.fetched:6} "
                  f"new {r.inserted:6} revised {r.revised:5}")
    print(f"\n{failed} job(s) failed" if failed else "\nall jobs succeeded")
    return 1 if failed else 0


def cmd_check(conn, catalog) -> int:
    findings = quality.run(conn, catalog, db.utcnow())
    if findings:
        print(quality.summarize(findings).to_string(index=False))
    errors = sum(f.severity == "error" for f in findings)
    print(f"\n{errors} error(s), {len(findings) - errors} warning(s)")
    return 1 if errors else 0


def cmd_status(conn, catalog) -> int:
    for title, sql in (
        ("Daily bars", "SELECT symbol, count(*) n, min(trade_date) first, max(trade_date) last "
                       "FROM daily_bars GROUP BY symbol"),
        ("Hourly bars", "SELECT symbol, count(*) n, min(start_utc) first, max(start_utc) last "
                        "FROM hourly_bars GROUP BY symbol"),
        ("Fundamentals", "SELECT series_id, name, frequency, count(*) n, max(period_end) last "
                         "FROM observations JOIN series USING (series_id) GROUP BY series_id "
                         "ORDER BY commodity, frequency"),
        ("Revisions", "SELECT dataset, entity, count(*) n, max(detected_at) last "
                      "FROM revisions GROUP BY dataset, entity"),
    ):
        frame = pd.read_sql(sql, conn)
        print(f"\n{title}\n{frame.to_string(index=False) if len(frame) else '(none)'}")
    return 0


COMMANDS = {"refresh": cmd_refresh, "check": cmd_check, "status": cmd_status}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cplat", description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    args = parser.parse_args(argv)
    catalog = load_catalog()
    conn = db.connect(db_path())
    try:
        db.init(conn, catalog)
        return COMMANDS[args.command](conn, catalog)
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
