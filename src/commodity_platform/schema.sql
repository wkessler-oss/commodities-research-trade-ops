CREATE TABLE IF NOT EXISTS instruments (
    symbol TEXT PRIMARY KEY,
    source_symbol TEXT NOT NULL,
    name TEXT NOT NULL,
    asset_class TEXT NOT NULL CHECK (asset_class IN ('future', 'etf')),
    commodity TEXT NOT NULL,
    unit TEXT NOT NULL,
    multiplier REAL NOT NULL,
    tick REAL NOT NULL
);

-- Completed daily sessions only.
CREATE TABLE IF NOT EXISTS daily_bars (
    symbol TEXT NOT NULL REFERENCES instruments (symbol),
    trade_date TEXT NOT NULL,
    open REAL, high REAL, low REAL,
    close REAL NOT NULL,
    adj_close REAL,
    volume REAL,
    first_seen_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (symbol, trade_date)
);

-- Completed hourly bars, start time in UTC.
CREATE TABLE IF NOT EXISTS hourly_bars (
    symbol TEXT NOT NULL REFERENCES instruments (symbol),
    start_utc TEXT NOT NULL,
    open REAL, high REAL, low REAL,
    close REAL NOT NULL,
    volume REAL,
    first_seen_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (symbol, start_utc)
);

CREATE TABLE IF NOT EXISTS series (
    series_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    commodity TEXT NOT NULL,
    category TEXT NOT NULL,
    frequency TEXT NOT NULL CHECK (frequency IN ('daily', 'weekly', 'monthly')),
    unit TEXT NOT NULL,
    release_lag_days INTEGER NOT NULL CHECK (release_lag_days >= 0)
);

CREATE TABLE IF NOT EXISTS observations (
    series_id TEXT NOT NULL REFERENCES series (series_id),
    period_end TEXT NOT NULL,
    value REAL NOT NULL,
    first_seen_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (series_id, period_end)
);

-- Append-only audit trail: what a stored number was before the source changed it.
CREATE TABLE IF NOT EXISTS revisions (
    id INTEGER PRIMARY KEY,
    dataset TEXT NOT NULL,
    entity TEXT NOT NULL,
    period TEXT NOT NULL,
    field TEXT NOT NULL,
    old_value REAL,
    new_value REAL,
    detected_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_revisions_entity ON revisions (dataset, entity, period);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    id INTEGER PRIMARY KEY,
    dataset TEXT NOT NULL,
    entity TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ok', 'failed')),
    fetched INTEGER NOT NULL DEFAULT 0,
    inserted INTEGER NOT NULL DEFAULT 0,
    revised INTEGER NOT NULL DEFAULT 0,
    error TEXT
);

CREATE TABLE IF NOT EXISTS quality_runs (
    id INTEGER PRIMARY KEY,
    ran_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS quality_findings (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES quality_runs (id),
    check_name TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('error', 'warning')),
    entity TEXT NOT NULL,
    period TEXT,
    detail TEXT NOT NULL
);

-- Earliest date each observation can safely be used in a backtest.
CREATE VIEW IF NOT EXISTS observations_pit AS
SELECT o.series_id, o.period_end, o.value,
       date(o.period_end, '+' || s.release_lag_days || ' days') AS available_on
FROM observations o JOIN series s USING (series_id);
