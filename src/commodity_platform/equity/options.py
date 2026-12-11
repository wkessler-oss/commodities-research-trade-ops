"""What the option market prices around earnings: implied volatility by expiry, the smile
and its skew, and the move it implies on the next earnings day, against the moves the
shares have made on past earnings days.

Real data only: option quotes snapshotted once a trading day, the 13-week Treasury bill
yield, the companies' 8-K filings and daily share closes.

Method, in brief:
- Each expiry's forward comes from put-call parity at strikes near the money, so
  dividends are priced in without being forecast. Payoffs are discounted at the bill rate.
- Implied volatilities are Black's, from the bid, the ask and their midpoint, using only
  out-of-the-money options: puts below the forward, calls above. The listed options are
  American; out of the money, the early-exercise premium is small, and it is ignored.
- A smile is a quadratic in log-moneyness fitted to the midpoint volatilities, weighted
  by how tight each quote is. At-the-money volatility is the fit at the forward; the
  25-delta volatilities are read off it, never extrapolated beyond the quoted strikes.
- The earnings move: an expiry just after earnings holds the earnings day's variance on
  top of the ordinary daily variance; the expiry just before holds only the ordinary.
  With the ordinary volatility assumed the same in both, the earnings day's variance is
  T_after x (vol_after^2 - vol_before^2). Its square root is the standard deviation of
  the earnings-day move; times sqrt(2/pi), the expected size of the move.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field
from datetime import date, time, timedelta

import numpy as np
import pandas as pd

from ..config import Catalog, Company
from ..ingestion.options import NEW_YORK, RATE_SERIES

DAYS_A_YEAR = 365
NEAR = 0.10                  # strikes within 10% of the share price set the forward
MIN_DAYS = 3                 # expiries closer than this are left out
MIN_POINTS = 4               # quotes a smile needs, with at least one on each side
WINDOW_SDS = 2.5             # smile fitted within this many standard deviations
MIN_SPREAD = 0.005           # a vol spread below half a point is weighted as half a point
GOOD_HALF_SPREAD = 0.05      # an expiry quoted wider than +/- 5 vol points is a last resort
MAX_HALF_SPREAD = 0.12       # and one wider than +/- 12 points is left out
D1_25 = 0.6744897501960817   # N^-1(0.75): |d1| of a 25-delta option
CLOSE = time(16, 0)
STUDY_DAYS = 10              # sessions either side of earnings in the event study
NORMAL_SESSIONS = 60         # an ordinary day: median absolute move over these sessions
BILL_DAYS = 91


def ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black(forward: float, strike: float, years: float, discount: float, vol: float,
          call: bool) -> float:
    """Black's price of a European option on a forward."""
    sd = vol * math.sqrt(years)
    d1 = (math.log(forward / strike) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    if call:
        return discount * (forward * ncdf(d1) - strike * ncdf(d2))
    return discount * (strike * ncdf(-d2) - forward * ncdf(-d1))


def implied_vol(price: float | None, forward: float, strike: float, years: float,
                discount: float, call: bool, low: float = 1e-3, high: float = 5.0) -> float:
    """The volatility at which Black's price equals the given price; NaN if none does."""
    if price is None or not np.isfinite(price):
        return np.nan
    if not black(forward, strike, years, discount, low, call) < price < black(
            forward, strike, years, discount, high, call):
        return np.nan
    for _ in range(80):
        mid = 0.5 * (low + high)
        if black(forward, strike, years, discount, mid, call) < price:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def bill_rate(yield_pct: float) -> float:
    """Continuously compounded rate from a 13-week bill's discount yield in percent."""
    price = 1.0 - yield_pct / 100.0 * BILL_DAYS / 360.0
    return -math.log(price) * DAYS_A_YEAR / BILL_DAYS


# --- one expiry ---

@dataclass
class Smile:
    expiry: date
    days: int
    years: float
    forward: float
    discount: float
    atm: float
    atm_bid: float
    atm_ask: float
    put25: float
    call25: float
    half_spread: float              # typical half bid-ask spread, in volatility
    points: pd.DataFrame = field(repr=False)

    @property
    def rr25(self) -> float:
        """Risk reversal: 25-delta call vol less 25-delta put vol. Negative: puts dearer."""
        return self.call25 - self.put25

    @property
    def put_skew(self) -> float:
        return self.put25 - self.atm

    @property
    def good(self) -> bool:
        return self.half_spread <= GOOD_HALF_SPREAD


def _valid(bid: float | None, ask: float | None) -> bool:
    return (bid is not None and ask is not None and np.isfinite(bid) and np.isfinite(ask)
            and 0 < bid <= ask)


def forward_price(quotes: pd.DataFrame, spot: float, discount: float) -> float | None:
    """Median over near strikes of K + (call - put) / discount, from midpoints."""
    wide = quotes.pivot_table(index="strike", columns="option_right",
                              values=["bid", "ask"], aggfunc="first")
    estimates = []
    for strike, r in wide.iterrows():
        if abs(strike / spot - 1) > NEAR:
            continue
        try:
            cb, ca, pb, pa = r["bid", "C"], r["ask", "C"], r["bid", "P"], r["ask", "P"]
        except KeyError:
            return None
        if _valid(cb, ca) and _valid(pb, pa):
            estimates.append(strike + ((cb + ca) / 2 - (pb + pa) / 2) / discount)
    return float(np.median(estimates)) if len(estimates) >= 2 else None


def _fit(k: np.ndarray, vol: np.ndarray, weight: np.ndarray) -> np.poly1d:
    degree = 2 if len(k) >= 5 else 1
    return np.poly1d(np.polyfit(k, vol, degree, w=weight))


def _delta_strike(curve: np.poly1d, years: float, lo: float, hi: float,
                  target: float) -> float:
    """Log-moneyness in [lo, hi] where d1 = target on the fitted smile; NaN if outside."""
    def gap(k: float) -> float:
        sd = curve(k) * math.sqrt(years)
        return (-k + 0.5 * sd * sd) / sd - target if sd > 0 else np.nan

    g_lo, g_hi = gap(lo), gap(hi)
    if not (np.isfinite(g_lo) and np.isfinite(g_hi)) or g_lo * g_hi > 0:
        return np.nan
    for _ in range(60):          # d1 falls as the strike rises
        mid = 0.5 * (lo + hi)
        if gap(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def smile(quotes: pd.DataFrame, spot: float, asof: date, expiry: date,
          rate: float) -> tuple[Smile | None, str]:
    """The fitted smile of one expiry, or None and the reason."""
    days = (expiry - asof).days
    if days < MIN_DAYS:
        return None, f"expires in {days} day(s)"
    years = days / DAYS_A_YEAR
    discount = math.exp(-rate * years)
    forward = forward_price(quotes, spot, discount)
    if forward is None:
        return None, "fewer than two near strikes quoted on both sides: no forward"
    rows = []
    for q in quotes.itertuples():
        call = q.option_right == "C"
        if call != (q.strike >= forward) or not _valid(q.bid, q.ask):
            continue
        vols = [implied_vol(p, forward, q.strike, years, discount, call)
                for p in (q.bid, (q.bid + q.ask) / 2, q.ask)]
        if all(np.isfinite(vols)):
            rows.append((q.strike, q.option_right, math.log(q.strike / forward), *vols))
    points = pd.DataFrame(rows, columns=["strike", "option_right", "log_moneyness",
                                         "bid_vol", "mid_vol", "ask_vol"])
    if len(points):
        width = max(0.05, WINDOW_SDS * points.mid_vol.median() * math.sqrt(years))
        points = points[points.log_moneyness.abs() <= width].reset_index(drop=True)
    k = points.log_moneyness.to_numpy()
    if len(points) < MIN_POINTS or not (k.min() < 0 < k.max()):
        return None, f"{len(points)} usable quotes, need {MIN_POINTS} spanning the forward"
    spread = (points.ask_vol - points.bid_vol).clip(lower=MIN_SPREAD).to_numpy()
    weight = 1.0 / spread
    curve = _fit(k, points.mid_vol.to_numpy(), weight)
    atm = float(curve(0.0))
    if atm <= 0:
        return None, "fitted at-the-money volatility is not positive"
    half_spread = float(np.median(spread) / 2)
    if half_spread > MAX_HALF_SPREAD:
        return None, f"quoted too wide to read: typical spread +/- {half_spread:.0%} in vol"
    points["fitted_vol"] = curve(k)
    put_k = _delta_strike(curve, years, k.min(), 0.0, D1_25)
    call_k = _delta_strike(curve, years, 0.0, k.max(), -D1_25)
    return Smile(
        expiry=expiry, days=days, years=years, forward=forward, discount=discount, atm=atm,
        atm_bid=float(_fit(k, points.bid_vol.to_numpy(), weight)(0.0)),
        atm_ask=float(_fit(k, points.ask_vol.to_numpy(), weight)(0.0)),
        put25=float(curve(put_k)) if np.isfinite(put_k) else np.nan,
        call25=float(curve(call_k)) if np.isfinite(call_k) else np.nan,
        half_spread=half_spread, points=points,
    ), ""


# --- stored data ---

def snapshot_days(conn: sqlite3.Connection, ticker: str) -> list[date]:
    rows = conn.execute("SELECT DISTINCT snapshot_date FROM option_quotes WHERE ticker = ? "
                        "ORDER BY snapshot_date", (ticker,)).fetchall()
    return [date.fromisoformat(r[0]) for r in rows]


def chain(conn: sqlite3.Connection, ticker: str, day: date) -> tuple[float, pd.DataFrame]:
    quotes = pd.read_sql_query(
        "SELECT underlying, expiry, option_right, strike, bid, ask FROM option_quotes "
        "WHERE ticker = ? AND snapshot_date = ?", conn, params=(ticker, day.isoformat()))
    if quotes.empty:
        raise ValueError(f"{ticker}: no option quotes for {day}")
    quotes["expiry"] = pd.to_datetime(quotes.expiry).dt.date
    return float(quotes.underlying.iloc[0]), quotes.drop(columns="underlying")


def rate_on(conn: sqlite3.Connection, day: date) -> tuple[float, date]:
    """The bill rate from the last close on or before the day, and that close's date."""
    row = conn.execute("SELECT trade_date, close FROM rate_bars WHERE series = ? AND "
                       "trade_date <= ? ORDER BY trade_date DESC LIMIT 1",
                       (RATE_SERIES, day.isoformat())).fetchone()
    if row is None:
        raise ValueError(f"no Treasury bill rate on or before {day}: run `cplat refresh`")
    return bill_rate(row[1]), date.fromisoformat(row[0])


@dataclass
class Surface:
    day: date
    spot: float
    rate: float
    smiles: list[Smile]
    skipped: list[tuple[date, str]]


def surface(conn: sqlite3.Connection, ticker: str, day: date) -> Surface:
    spot, quotes = chain(conn, ticker, day)
    rate, _ = rate_on(conn, day)
    smiles, skipped = [], []
    for expiry, group in quotes.groupby("expiry"):
        s, why = smile(group, spot, day, expiry, rate)
        if s is None:
            skipped.append((expiry, why))
        else:
            smiles.append(s)
    return Surface(day, spot, rate, smiles, skipped)


# --- earnings ---

def releases(conn: sqlite3.Connection, ticker: str) -> pd.DataFrame:
    """Every stored 8-K with results, accepted_at in New York time, oldest first."""
    frame = pd.read_sql_query(
        "SELECT accn, filing_date, accepted_at, items FROM earnings_releases "
        "WHERE ticker = ? ORDER BY accepted_at", conn, params=(ticker,))
    frame["accepted_at"] = pd.to_datetime(frame.accepted_at, utc=True).dt.tz_convert(NEW_YORK)
    frame["exhibit"] = frame["items"].str.split(",").map(lambda items: "9.01" in items)
    return frame


def main_releases(frame: pd.DataFrame) -> pd.DataFrame:
    """One release a quarter: some companies file a short trading update weeks before the
    results, under the same item. Both fall in the calendar quarter after the one they
    report, so the last filing of each calendar quarter is kept, preferring filings with
    the press release attached as an exhibit (item 9.01)."""
    if frame.empty:
        return frame
    f = frame.assign(quarter=frame.accepted_at.dt.tz_localize(None).dt.to_period("Q"))
    keep = (f.sort_values(["quarter", "exhibit", "accepted_at"])
             .groupby("quarter").tail(1).sort_values("accepted_at"))
    return keep.drop(columns="quarter").reset_index(drop=True)


def reaction_day(accepted: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.Timestamp | None:
    """The first session that could trade on the news: the same day if it was accepted
    before the close, else the next session."""
    day = pd.Timestamp(accepted.date())
    after = sessions[sessions > day] if accepted.time() >= CLOSE else sessions[sessions >= day]
    return after[0] if len(after) else None


def share_returns(conn: sqlite3.Connection, ticker: str) -> pd.Series:
    bars = pd.read_sql_query(
        "SELECT trade_date, close, adj_close FROM equity_bars WHERE ticker = ? "
        "ORDER BY trade_date", conn, params=(ticker,), parse_dates=["trade_date"])
    price = bars.adj_close.fillna(bars.close)
    return pd.Series(price.to_numpy(), bars.trade_date).pct_change().dropna()


def share_volume(conn: sqlite3.Connection, ticker: str) -> pd.Series:
    bars = pd.read_sql_query(
        "SELECT trade_date, volume FROM equity_bars WHERE ticker = ? ORDER BY trade_date",
        conn, params=(ticker,), parse_dates=["trade_date"])
    return pd.Series(bars.volume.to_numpy(), bars.trade_date)


def earnings_moves(main: pd.DataFrame, returns: pd.Series,
                   volume: pd.Series | None = None) -> pd.DataFrame:
    """The share price move on each release's reaction day, against an ordinary day's.
    Volume against its median over the same sessions checks the timing: the market's
    reaction should fall on the reaction day, not the day after."""
    sessions = returns.index
    rows = []
    for r in main.itertuples():
        day = reaction_day(r.accepted_at, sessions)
        if day is None:
            continue
        before = returns[returns.index < day].tail(NORMAL_SESSIONS)
        if len(before) < NORMAL_SESSIONS // 2:
            continue
        move = float(returns[day])
        normal = float(before.abs().median())
        ratio = np.nan
        if volume is not None and day in volume.index:
            usual = volume[before.index].median()
            ratio = float(volume[day] / usual) if usual else np.nan
        rows.append({"filing_date": r.filing_date,
                     "accepted_at": r.accepted_at.strftime("%Y-%m-%d %H:%M"),
                     "timing": "after the close" if r.accepted_at.time() >= CLOSE
                     else "before the close", "reaction_day": day.date(), "move": move,
                     "abs_move": abs(move), "normal_move": normal,
                     "times_normal": abs(move) / normal if normal else np.nan,
                     "volume_ratio": ratio})
    return pd.DataFrame(rows, columns=["filing_date", "accepted_at", "timing",
                                       "reaction_day", "move", "abs_move", "normal_move",
                                       "times_normal", "volume_ratio"])


def event_study(moves: pd.DataFrame, returns: pd.Series) -> pd.DataFrame:
    """Median absolute move by session relative to earnings, over past releases. The
    median, as for an ordinary day, so one crash day does not dominate."""
    sessions = returns.index
    rows = []
    for day in pd.to_datetime(moves.reaction_day):
        at = sessions.get_loc(day)
        for offset in range(-STUDY_DAYS, STUDY_DAYS + 1):
            if 0 <= at + offset < len(sessions):
                rows.append((offset, abs(returns.iloc[at + offset])))
    frame = pd.DataFrame(rows, columns=["offset", "abs_move"])
    if frame.empty:
        return pd.DataFrame(columns=["offset", "median_abs_move", "events"])
    return (frame.groupby("offset").abs_move.agg(["median", "size"])
            .rename(columns={"median": "median_abs_move", "size": "events"}).reset_index())


def next_release(main: pd.DataFrame, today: date) -> dict | None:
    """Expected date of the next results: the release four quarters back, plus 52 weeks
    (same weekday), with that release's timing. None if no release a year back to go on."""
    for r in main.itertuples():
        accepted = r.accepted_at + pd.Timedelta(weeks=52)
        if accepted.date() > today:
            day = accepted.date()
            if accepted.time() >= CLOSE:
                day += timedelta(days=1)
            while day.weekday() >= 5:
                day += timedelta(days=1)
            return {"release_date": accepted.date(), "reaction_day": day,
                    "based_on": r.filing_date,
                    "timing": "after the close" if accepted.time() >= CLOSE
                    else "before the close"}
    return None


def event_move(smiles: list[Smile], reaction: date) -> dict:
    """The earnings-day move implied by the expiries either side of the reaction day."""
    out = {"pre_expiry": None, "post_expiry": None, "pre_atm": np.nan, "post_atm": np.nan,
           "event_sd": np.nan, "expected_move": np.nan, "expected_move_low": np.nan,
           "expected_move_high": np.nan, "post_rr25": np.nan, "pre_rr25": np.nan,
           "note": ""}

    # After: the first expiry to include earnings, whatever its quotes, since any later
    # one may include the next quarter's too. Before: the last tightly quoted expiry,
    # else the last one.
    before = [s for s in smiles if s.expiry < reaction]
    before = [s for s in before if s.good] or before
    pre = max(before, key=lambda s: s.expiry, default=None)
    post = min((s for s in smiles if s.expiry >= reaction), key=lambda s: s.expiry,
               default=None)
    if pre is None or post is None:
        out["note"] = "no usable expiry " + ("before" if pre is None else "after") + \
                      " earnings"
        return out
    out.update(pre_expiry=pre.expiry, post_expiry=post.expiry, pre_atm=pre.atm,
               post_atm=post.atm, pre_rr25=pre.rr25, post_rr25=post.rr25)

    def variance(after: float, before: float) -> float:
        return post.years * (after ** 2 - before ** 2)

    var = variance(post.atm, pre.atm)
    if var <= 0:
        out["note"] = ("the expiry after earnings is priced no higher than the one before: "
                       "no earnings premium to measure")
        return out
    root = math.sqrt(2 / math.pi)
    # The range: the after-earnings expiry at its bid against the one before at its ask,
    # and the other way round.
    out.update(event_sd=math.sqrt(var), expected_move=math.sqrt(var) * root,
               expected_move_low=math.sqrt(max(variance(post.atm_bid, pre.atm_ask), 0)) * root,
               expected_move_high=math.sqrt(max(variance(post.atm_ask, pre.atm_bid), 0)) * root)
    return out


# --- per company ---

@dataclass
class OptionsView:
    company: Company
    surface: Surface
    rate_date: date
    term: pd.DataFrame
    points: pd.DataFrame
    moves: pd.DataFrame
    study: pd.DataFrame
    upcoming: dict | None
    event: dict
    history: pd.DataFrame
    findings: list[dict]

    def row(self) -> dict:
        e, m = self.event, self.moves
        recent = m.tail(12)
        return {
            "ticker": self.company.ticker, "snapshot": self.surface.day,
            "spot": self.surface.spot, "rate": self.surface.rate,
            "next_earnings": self.upcoming["reaction_day"] if self.upcoming else None,
            "pre_expiry": e["pre_expiry"], "pre_atm": e["pre_atm"],
            "post_expiry": e["post_expiry"], "post_atm": e["post_atm"],
            "expected_move": e["expected_move"], "expected_move_low": e["expected_move_low"],
            "expected_move_high": e["expected_move_high"],
            "median_past_move": recent.abs_move.median() if len(recent) else np.nan,
            "mean_past_move": recent.abs_move.mean() if len(recent) else np.nan,
            "past_events": len(recent),
            "implied_vs_past": (e["expected_move"] / recent.abs_move.mean()
                                if len(recent) else np.nan),
            "post_rr25": e["post_rr25"],
        }


def term_frame(s: Surface, reaction: date | None) -> pd.DataFrame:
    rows = [{"expiry": x.expiry, "days": x.days, "forward": x.forward, "atm": x.atm,
             "atm_bid": x.atm_bid, "atm_ask": x.atm_ask, "half_spread": x.half_spread,
             "put25": x.put25, "call25": x.call25, "rr25": x.rr25, "put_skew": x.put_skew,
             "quotes": len(x.points),
             "spans_earnings": reaction is not None and x.expiry >= reaction}
            for x in sorted(s.smiles, key=lambda x: x.expiry)]
    return pd.DataFrame(rows, columns=["expiry", "days", "forward", "atm", "atm_bid",
                                       "atm_ask", "half_spread", "put25", "call25", "rr25",
                                       "put_skew", "quotes", "spans_earnings"])


def history(conn: sqlite3.Connection, ticker: str, main: pd.DataFrame,
            moves: pd.DataFrame) -> pd.DataFrame:
    """Each stored snapshot's at-the-money vols and implied earnings move, measured against
    the next release as it then stood: the actual one once it has happened."""
    past = pd.to_datetime(moves.reaction_day).dt.date.tolist() if len(moves) else []
    rows = []
    for day in snapshot_days(conn, ticker):
        try:
            s = surface(conn, ticker, day)
        except ValueError:
            continue
        actual = [d for d in past if d > day]
        if actual:
            reaction = min(actual)
        else:
            upcoming = next_release(main, day)
            if upcoming is None:
                continue
            reaction = upcoming["reaction_day"]
        e = event_move(s.smiles, reaction)
        front = min(s.smiles, key=lambda x: x.expiry, default=None)
        rows.append({"snapshot": day, "spot": s.spot, "earnings_day": reaction,
                     "front_atm": front.atm if front else np.nan, "pre_atm": e["pre_atm"],
                     "post_atm": e["post_atm"], "expected_move": e["expected_move"],
                     "post_rr25": e["post_rr25"]})
    return pd.DataFrame(rows, columns=["snapshot", "spot", "earnings_day", "front_atm",
                                       "pre_atm", "post_atm", "expected_move", "post_rr25"])


def analyse(conn: sqlite3.Connection, company: Company, day: date | None = None
            ) -> OptionsView:
    ticker = company.ticker
    days = snapshot_days(conn, ticker)
    if not days:
        raise ValueError(f"{ticker}: no option quotes stored")
    day = day or days[-1]
    s = surface(conn, ticker, day)
    _, rate_date = rate_on(conn, day)
    findings = [{"ticker": ticker, "check": "expiry left out", "detail": f"{exp}: {why}"}
                for exp, why in s.skipped]
    for x in s.smiles:
        if not x.good:
            findings.append({"ticker": ticker, "check": "wide quotes", "detail":
                             f"{x.expiry}: typical spread +/- {x.half_spread:.1%} in vol"})
    every = releases(conn, ticker)
    main = main_releases(every)
    dropped = len(every) - len(main)
    if dropped:
        findings.append({"ticker": ticker, "check": "trading updates", "detail":
                         f"{dropped} 8-K(s) with results left out: an earlier filing in a "
                         "quarter that also has the full release"})
    returns = share_returns(conn, ticker)
    moves = earnings_moves(main, returns, share_volume(conn, ticker))
    upcoming = next_release(main, day)
    if upcoming is None:
        findings.append({"ticker": ticker, "check": "next earnings", "detail":
                         "no release a year back to estimate the next one from"})
        event = event_move([], day)
        event["note"] = "next earnings date unknown"
    else:
        event = event_move(s.smiles, upcoming["reaction_day"])
    if event["note"]:
        findings.append({"ticker": ticker, "check": "earnings move", "detail": event["note"]})
    points = pd.concat([x.points.assign(expiry=x.expiry) for x in s.smiles],
                       ignore_index=True) if s.smiles else pd.DataFrame()
    return OptionsView(
        company=company, surface=s, rate_date=rate_date,
        term=term_frame(s, upcoming["reaction_day"] if upcoming else None),
        points=points, moves=moves, study=event_study(moves, returns), upcoming=upcoming,
        event=event, history=history(conn, ticker, main, moves), findings=findings)


def run(conn: sqlite3.Connection, catalog: Catalog) -> list[OptionsView]:
    """A view for each company with stored option quotes."""
    views = []
    for company in catalog.companies:
        if snapshot_days(conn, company.ticker):
            views.append(analyse(conn, company))
    if not views:
        raise ValueError("No option quotes stored: run `cplat refresh`")
    return views
