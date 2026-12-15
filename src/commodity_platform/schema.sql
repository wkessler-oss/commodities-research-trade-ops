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

-- Facts from SEC filings (XBRL company facts), one row per fact and filing: a later
-- restatement of the same period is a new row, the original stays.
CREATE TABLE IF NOT EXISTS sec_facts (
    ticker TEXT NOT NULL,
    fact_key TEXT NOT NULL,
    val REAL NOT NULL,
    taxonomy TEXT NOT NULL,
    tag TEXT NOT NULL,
    unit TEXT NOT NULL,
    period_start TEXT,
    period_end TEXT NOT NULL,
    form TEXT NOT NULL,
    fiscal_year INTEGER,
    fiscal_period TEXT,
    accn TEXT NOT NULL,
    filed TEXT NOT NULL,
    first_seen_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (ticker, fact_key)
);
CREATE INDEX IF NOT EXISTS sec_facts_tag ON sec_facts (ticker, tag);

-- Full-year facts from the latest 10-K's own XBRL file with at most one dimension: the
-- figures the company-facts API leaves out, such as sales and production by product.
CREATE TABLE IF NOT EXISTS sec_filing_facts (
    ticker TEXT NOT NULL,
    fact_key TEXT NOT NULL,
    val REAL NOT NULL,
    tag TEXT NOT NULL,
    unit TEXT NOT NULL,
    axis TEXT NOT NULL,
    member TEXT NOT NULL,
    period_start TEXT NOT NULL,
    period_end TEXT NOT NULL,
    accn TEXT NOT NULL,
    filed TEXT NOT NULL,
    first_seen_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (ticker, fact_key)
);

-- Completed daily sessions of the modeled companies' shares.
CREATE TABLE IF NOT EXISTS equity_bars (
    ticker TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    open REAL, high REAL, low REAL,
    close REAL NOT NULL,
    adj_close REAL,
    volume REAL,
    first_seen_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (ticker, trade_date)
);

-- Each 8-K that reports results of operations (item 2.02): when earnings came out.
-- accepted_at is the SEC's acceptance time, in UTC.
CREATE TABLE IF NOT EXISTS earnings_releases (
    ticker TEXT NOT NULL,
    accn TEXT NOT NULL,
    filing_date TEXT NOT NULL,
    accepted_at TEXT NOT NULL,
    items TEXT NOT NULL,
    first_seen_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (ticker, accn)
);

-- Option quotes on the modeled companies' shares, one snapshot per trading day: the
-- chain as it stood when the refresh ran. quote_key is snapshot:expiry:right:strike.
CREATE TABLE IF NOT EXISTS option_quotes (
    ticker TEXT NOT NULL,
    quote_key TEXT NOT NULL,
    snapshot_date TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    underlying REAL NOT NULL,
    expiry TEXT NOT NULL,
    option_right TEXT NOT NULL CHECK (option_right IN ('C', 'P')),
    strike REAL NOT NULL,
    bid REAL,
    ask REAL,
    last REAL,
    volume REAL,
    open_interest REAL,
    first_seen_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (ticker, quote_key)
);
CREATE INDEX IF NOT EXISTS option_quotes_day ON option_quotes (ticker, snapshot_date);

-- Daily closes of reference interest rates, in percent (the 13-week Treasury bill).
CREATE TABLE IF NOT EXISTS rate_bars (
    series TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    open REAL, high REAL, low REAL,
    close REAL NOT NULL,
    adj_close REAL,
    volume REAL,
    first_seen_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (series, trade_date)
);

-- Daily population-weighted degree days over the contiguous US (NOAA CPC).
CREATE TABLE IF NOT EXISTS degree_days (
    series TEXT NOT NULL,                -- CONUS_HDD or CONUS_CDD
    day TEXT NOT NULL,
    value REAL NOT NULL CHECK (value >= 0),
    first_seen_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (series, day)
);

-- Daily settlements of single futures contracts: the curve. A contract stays stored after
-- it expires, when the source stops serving it.
CREATE TABLE IF NOT EXISTS futures_bars (
    contract TEXT NOT NULL,              -- root, month letter and year, e.g. CLF27
    trade_date TEXT NOT NULL,
    root TEXT NOT NULL REFERENCES instruments (symbol),
    delivery TEXT NOT NULL,              -- contract month, YYYY-MM
    open REAL, high REAL, low REAL,
    close REAL NOT NULL,
    volume REAL,
    first_seen_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (contract, trade_date)
);
CREATE INDEX IF NOT EXISTS futures_bars_root ON futures_bars (root, trade_date);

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

-- Simulated trade operations. Every row below is synthetic and says so: the CHECK on
-- `simulated` means nothing else can be stored here. Prices come from stored market data.
CREATE TABLE IF NOT EXISTS sim_runs (
    run_id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    seed INTEGER NOT NULL,
    first_date TEXT NOT NULL,
    last_date TEXT NOT NULL,
    clock_utc TEXT NOT NULL,
    params TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS accounts (
    account_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    strategy TEXT NOT NULL,
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1)
);

CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES sim_runs (run_id),
    symbol TEXT NOT NULL REFERENCES instruments (symbol),
    contract TEXT,                       -- futures contract, e.g. CLF27; NULL for ETFs
    side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    quantity REAL NOT NULL CHECK (quantity > 0),
    order_type TEXT NOT NULL CHECK (order_type IN ('MARKET', 'LIMIT')),
    limit_price REAL,
    trader TEXT NOT NULL,
    broker TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    arrival_utc TEXT NOT NULL,
    arrival_price REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('NEW', 'PARTIALLY_FILLED', 'FILLED', 'CANCELLED',
                                         'REJECTED')),
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1),
    CHECK ((order_type = 'LIMIT') = (limit_price IS NOT NULL))
);

CREATE TABLE IF NOT EXISTS executions (
    exec_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders (order_id),
    exec_utc TEXT NOT NULL,
    quantity REAL NOT NULL CHECK (quantity > 0),
    price REAL NOT NULL,
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1)
);

-- One row per account's share of a filled order: the trade that confirms and settles.
CREATE TABLE IF NOT EXISTS allocations (
    alloc_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL REFERENCES orders (order_id),
    account_id TEXT NOT NULL REFERENCES accounts (account_id),
    quantity REAL NOT NULL CHECK (quantity > 0),
    price REAL NOT NULL,                 -- the order's average fill price
    trade_date TEXT NOT NULL,
    settle_date TEXT NOT NULL,
    method TEXT NOT NULL CHECK (method IN ('DVP', 'CLEARED')),
    status TEXT NOT NULL CHECK (status IN ('ALLOCATED', 'CONFIRMED', 'FAILED', 'SETTLED',
                                           'CLEARED')),
    broker_ref TEXT,
    confirmed_utc TEXT,
    settled_utc TEXT,
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1)
);

-- Append-only audit trail of every state change.
CREATE TABLE IF NOT EXISTS lifecycle_events (
    event_id INTEGER PRIMARY KEY,
    entity TEXT NOT NULL CHECK (entity IN ('order', 'allocation')),
    entity_id TEXT NOT NULL,
    state TEXT NOT NULL,
    at_utc TEXT NOT NULL,
    detail TEXT,
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1)
);
CREATE INDEX IF NOT EXISTS ix_lifecycle_entity ON lifecycle_events (entity, entity_id);
CREATE INDEX IF NOT EXISTS ix_executions_order ON executions (order_id);
CREATE INDEX IF NOT EXISTS ix_allocations_order ON allocations (order_id);

-- Counterparty records as received (simulated): broker confirmations and the custodian's
-- settlement report. A correction, status change or cancellation is a new version.
CREATE TABLE IF NOT EXISTS cpty_records (
    record_id INTEGER PRIMARY KEY,
    source TEXT NOT NULL CHECK (source IN ('BROKER', 'CUSTODIAN')),
    counterparty TEXT NOT NULL,
    ext_ref TEXT NOT NULL,
    version INTEGER NOT NULL,
    received_utc TEXT NOT NULL,
    superseded_utc TEXT,
    client_ref TEXT,                     -- the desk's allocation id, as quoted
    account_id TEXT,
    symbol TEXT,
    contract TEXT,
    side TEXT,
    quantity REAL,
    price REAL,                          -- broker only
    amount REAL,                         -- custodian only: cash to settle
    trade_date TEXT,
    settle_date TEXT,
    settle_status TEXT CHECK (settle_status IN ('PENDING', 'FAILED', 'SETTLED')),
    cancelled INTEGER NOT NULL DEFAULT 0 CHECK (cancelled IN (0, 1)),
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1),
    UNIQUE (source, ext_ref, version)
);

-- The errors injected into those records, and when each was corrected (simulated truth,
-- used only to score the reconciliation engine).
CREATE TABLE IF NOT EXISTS cpty_injections (
    injection_id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    counterparty TEXT NOT NULL,
    ext_ref TEXT NOT NULL,
    alloc_id TEXT,
    error TEXT NOT NULL,
    field TEXT,
    desk_value TEXT,
    injected_value TEXT,
    injected_utc TEXT NOT NULL,
    corrected_utc TEXT,
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1)
);

-- Reconciliation results. Derived from simulated trades, so marked simulated too.
CREATE TABLE IF NOT EXISTS recon_runs (
    recon_run_id INTEGER PRIMARY KEY,
    sim_run_id INTEGER NOT NULL REFERENCES sim_runs (run_id),
    created_at TEXT NOT NULL,
    first_date TEXT NOT NULL,
    last_date TEXT NOT NULL,
    days INTEGER NOT NULL,
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1)
);

CREATE TABLE IF NOT EXISTS recon_breaks (
    break_id TEXT PRIMARY KEY,
    recon_run_id INTEGER NOT NULL REFERENCES recon_runs (recon_run_id),
    source TEXT NOT NULL,
    counterparty TEXT NOT NULL,
    category TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('break', 'exception')),
    alloc_id TEXT,
    ext_ref TEXT,
    trade_date TEXT NOT NULL,
    field TEXT,
    desk_value TEXT,
    cpty_value TEXT,
    difference REAL,
    opened_on TEXT NOT NULL,
    last_seen_on TEXT NOT NULL,
    resolved_on TEXT,
    age_days INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('OPEN', 'RESOLVED')),
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1)
);

-- Each trade's first reconciliation against each source.
CREATE TABLE IF NOT EXISTS recon_trades (
    recon_run_id INTEGER NOT NULL REFERENCES recon_runs (recon_run_id),
    source TEXT NOT NULL,
    alloc_id TEXT NOT NULL,
    counterparty TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    first_recon TEXT NOT NULL,
    clean_first_time INTEGER NOT NULL,
    ever_broken INTEGER NOT NULL,
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1),
    PRIMARY KEY (source, alloc_id)
);

CREATE TABLE IF NOT EXISTS recon_daily (
    recon_run_id INTEGER NOT NULL REFERENCES recon_runs (recon_run_id),
    recon_date TEXT NOT NULL,
    source TEXT NOT NULL,
    trades INTEGER NOT NULL,
    new_trades INTEGER NOT NULL,
    new_with_break INTEGER NOT NULL,
    open_breaks INTEGER NOT NULL,
    open_exceptions INTEGER NOT NULL,
    opened INTEGER NOT NULL,
    resolved INTEGER NOT NULL,
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1),
    PRIMARY KEY (recon_date, source)
);

-- Orders the simulation made wrong on purpose, to test the pre-trade checks (simulated).
CREATE TABLE IF NOT EXISTS order_injections (
    order_id TEXT PRIMARY KEY REFERENCES orders (order_id),
    error TEXT NOT NULL,
    detail TEXT NOT NULL,
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1)
);

-- Risk results for the simulated desk.
CREATE TABLE IF NOT EXISTS risk_runs (
    risk_run_id INTEGER PRIMARY KEY,
    sim_run_id INTEGER NOT NULL REFERENCES sim_runs (run_id),
    created_at TEXT NOT NULL,
    limits TEXT NOT NULL,
    stress TEXT NOT NULL,                -- the stress scenarios used, as JSON
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1)
);

-- Every limit alert: pre-trade at order entry, and end of day.
CREATE TABLE IF NOT EXISTS risk_alerts (
    alert_id INTEGER PRIMARY KEY,
    risk_run_id INTEGER NOT NULL REFERENCES risk_runs (risk_run_id),
    stage TEXT NOT NULL CHECK (stage IN ('PRE_TRADE', 'END_OF_DAY')),
    at_utc TEXT NOT NULL,
    date TEXT NOT NULL,
    check_name TEXT NOT NULL,
    scope TEXT NOT NULL,
    entity TEXT NOT NULL,
    value REAL NOT NULL,
    limit_value REAL NOT NULL,
    utilization REAL NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('REJECT', 'WARN', 'BREACH')),
    detail TEXT NOT NULL,
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1)
);
CREATE INDEX IF NOT EXISTS ix_risk_alerts_date ON risk_alerts (date);

CREATE TABLE IF NOT EXISTS risk_daily (
    risk_run_id INTEGER NOT NULL REFERENCES risk_runs (risk_run_id),
    date TEXT PRIMARY KEY,
    net_value REAL NOT NULL,
    gross_value REAL NOT NULL,
    pnl REAL NOT NULL,
    held_pnl REAL NOT NULL,
    cum_pnl REAL NOT NULL,
    drawdown REAL NOT NULL,
    var_99 REAL NOT NULL,
    es_975 REAL NOT NULL,
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1)
);

CREATE TABLE IF NOT EXISTS risk_positions (
    risk_run_id INTEGER NOT NULL REFERENCES risk_runs (risk_run_id),
    date TEXT NOT NULL,
    account_id TEXT NOT NULL,
    key TEXT NOT NULL,                   -- futures contract, or ETF symbol
    symbol TEXT NOT NULL,
    quantity REAL NOT NULL,
    mark REAL NOT NULL,
    market_value REAL NOT NULL,
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1),
    PRIMARY KEY (date, account_id, key)
);

-- The clearing broker's daily margin statements as received (simulated): one line per
-- account and contract. A correction or withdrawal is a new version of the line.
CREATE TABLE IF NOT EXISTS fcm_records (
    record_id INTEGER PRIMARY KEY,
    source TEXT NOT NULL CHECK (source = 'FCM'),
    counterparty TEXT NOT NULL,
    ext_ref TEXT NOT NULL,
    version INTEGER NOT NULL,
    received_utc TEXT NOT NULL,
    superseded_utc TEXT,
    client_ref TEXT NOT NULL,            -- statement date|account|contract
    statement_date TEXT NOT NULL,
    account_id TEXT NOT NULL,
    contract TEXT NOT NULL,
    symbol TEXT NOT NULL,
    quantity REAL NOT NULL,
    settle_price REAL NOT NULL,
    variation_margin REAL NOT NULL,      -- USD, positive paid to the account
    initial_margin REAL NOT NULL,        -- USD
    cancelled INTEGER NOT NULL DEFAULT 0 CHECK (cancelled IN (0, 1)),
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1),
    UNIQUE (ext_ref, version)
);

-- The errors injected into those statements, and when each was corrected (simulated
-- truth, used only to score the margin reconciliation).
CREATE TABLE IF NOT EXISTS fcm_injections (
    injection_id INTEGER PRIMARY KEY,
    ext_ref TEXT NOT NULL,
    line_ref TEXT,
    error TEXT NOT NULL,
    field TEXT,
    desk_value TEXT,
    injected_value TEXT,
    injected_utc TEXT NOT NULL,
    corrected_utc TEXT,
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1)
);

-- Estimated initial margin per contract (from real prices; see margin/rates.py).
CREATE TABLE IF NOT EXISTS margin_rates (
    symbol TEXT NOT NULL,
    effective_from TEXT NOT NULL,
    price REAL NOT NULL,
    move_99 REAL NOT NULL,
    initial_margin REAL NOT NULL,
    PRIMARY KEY (symbol, effective_from)
);

-- Margin results for the simulated desk.
CREATE TABLE IF NOT EXISTS margin_runs (
    margin_run_id INTEGER PRIMARY KEY,
    sim_run_id INTEGER NOT NULL REFERENCES sim_runs (run_id),
    created_at TEXT NOT NULL,
    first_date TEXT NOT NULL,
    last_date TEXT NOT NULL,
    days INTEGER NOT NULL,
    clearer TEXT NOT NULL,
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1)
);

-- The desk's own statement lines: what it expects the clearing broker to report.
CREATE TABLE IF NOT EXISTS margin_lines (
    margin_run_id INTEGER NOT NULL REFERENCES margin_runs (margin_run_id),
    line_ref TEXT PRIMARY KEY,
    date TEXT NOT NULL,
    account_id TEXT NOT NULL,
    contract TEXT NOT NULL,
    symbol TEXT NOT NULL,
    quantity REAL NOT NULL,
    settle_price REAL NOT NULL,
    variation_margin REAL NOT NULL,
    initial_margin REAL NOT NULL,
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1)
);

-- Per account and statement date: the desk's figures, its call, and the clearing
-- broker's call from its statement as received by the cutoff.
CREATE TABLE IF NOT EXISTS margin_calls (
    margin_run_id INTEGER NOT NULL REFERENCES margin_runs (margin_run_id),
    date TEXT NOT NULL,
    account_id TEXT NOT NULL,
    variation_margin REAL NOT NULL,
    initial_margin REAL NOT NULL,
    im_change REAL NOT NULL,
    call REAL NOT NULL,                  -- positive: the account pays
    fcm_call REAL,
    difference REAL,                     -- clearing broker's call minus the desk's
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1),
    PRIMARY KEY (date, account_id)
);

CREATE TABLE IF NOT EXISTS margin_breaks (
    break_id TEXT PRIMARY KEY,
    margin_run_id INTEGER NOT NULL REFERENCES margin_runs (margin_run_id),
    source TEXT NOT NULL,
    counterparty TEXT NOT NULL,
    category TEXT NOT NULL,
    kind TEXT NOT NULL,
    alloc_id TEXT,                       -- the desk's line
    ext_ref TEXT,
    trade_date TEXT NOT NULL,            -- statement date
    field TEXT,
    desk_value TEXT,
    cpty_value TEXT,
    difference REAL,
    opened_on TEXT NOT NULL,
    last_seen_on TEXT NOT NULL,
    resolved_on TEXT,
    age_days INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('OPEN', 'RESOLVED')),
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1)
);

-- Stress tests of the simulated desk: each scenario on each day's closing positions.
CREATE TABLE IF NOT EXISTS risk_stress (
    risk_run_id INTEGER NOT NULL REFERENCES risk_runs (risk_run_id),
    date TEXT NOT NULL,
    scenario TEXT NOT NULL,
    kind TEXT NOT NULL,
    pnl_worst REAL NOT NULL,             -- the desk's P&L at the worst point
    worst_on TEXT,                       -- historical replays: the session it fell on
    pnl_end REAL NOT NULL,               -- at the end of the replay
    futures_worst REAL NOT NULL,         -- the futures part: variation margin
    gross_after REAL NOT NULL,           -- gross exposure at the worst point
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1),
    PRIMARY KEY (date, scenario)
);

CREATE TABLE IF NOT EXISTS risk_stress_symbols (
    risk_run_id INTEGER NOT NULL REFERENCES risk_runs (risk_run_id),
    date TEXT NOT NULL,
    scenario TEXT NOT NULL,
    symbol TEXT NOT NULL,
    pnl REAL NOT NULL,                   -- at the scenario's worst point for the desk
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1),
    PRIMARY KEY (date, scenario, symbol)
);

-- The desk's P&L through each historical replay, on the last date's positions.
CREATE TABLE IF NOT EXISTS risk_stress_path (
    risk_run_id INTEGER NOT NULL REFERENCES risk_runs (risk_run_id),
    scenario TEXT NOT NULL,
    day TEXT NOT NULL,
    pnl REAL NOT NULL,
    simulated INTEGER NOT NULL DEFAULT 1 CHECK (simulated = 1),
    PRIMARY KEY (scenario, day)
);

-- What each scenario does to each instrument (from real prices; see risk/stress.py).
CREATE TABLE IF NOT EXISTS stress_moves (
    scenario TEXT NOT NULL,
    symbol TEXT NOT NULL,
    measure TEXT NOT NULL,               -- "price" (USD) or "return" (fraction)
    end_move REAL,
    low REAL,
    high REAL,
    gaps INTEGER,
    sessions INTEGER,
    m1 REAL,
    m2 REAL,
    m3 REAL,
    m6 REAL,
    m12 REAL,
    PRIMARY KEY (scenario, symbol)
);
