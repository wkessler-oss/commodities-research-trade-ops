"""Load the instrument and series catalog."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPIRY_RULES = {"wti", "henry_hub", "brent", "ulsd"}  # implemented in rolls.py
CATALOG_PATH = ROOT / "config" / "catalog.toml"
PRODUCTION_UNITS = ("boe", "mcfe")
COMPANY_KINDS = ("producer", "lng")


def db_path() -> Path:
    return Path(os.environ.get("COMMODITY_DB", ROOT / "data" / "platform.db"))


@dataclass(frozen=True)
class Instrument:
    symbol: str
    source_symbol: str
    name: str
    asset_class: str
    commodity: str
    unit: str
    multiplier: float
    tick: float
    allow_negative: bool = False
    spot_series: str | None = None
    spot_tolerance: float | None = None
    expiry_rule: str | None = None
    contract_symbol: str | None = None     # e.g. "CL{code}.NYM"; {code} is like F27
    curve_months: int = 0                   # contract months of the curve to store
    nearby_series: tuple[str, ...] = ()     # EIA series of contracts 2, 3, ...


@dataclass(frozen=True)
class Series:
    series_id: str
    area: str
    frequency: str
    commodity: str
    category: str
    name: str
    unit: str
    unit_text: str
    release_lag_days: int
    workbook: str | None = None
    ended: date | None = None     # the source stopped publishing after this date


@dataclass(frozen=True)
class Company:
    """A listed energy company, modeled from its SEC filings (see equity/).

    kind: "producer" (an oil or gas producer, modeled per unit of production) or "lng"
    (an LNG exporter, whose sales and EBITDA are fitted against the benchmark over the
    years from fit_from). revenue: the XBRL tag holding its sales. hedges_in_revenue /
    hedges_in_costs: tags of derivative gains the company books inside revenue or cost of
    sales, taken back out so the model sees results at market prices. impairments, capex:
    tags summed for each.
    """

    ticker: str
    cik: int
    name: str
    benchmark: str            # instrument symbol whose price drives the sales
    revenue: str
    capex: str
    kind: str = "producer"
    unit: str = ""            # producers: "boe" or "mcfe"
    hedges_in_revenue: str | None = None
    hedges_in_costs: str | None = None
    impairments: tuple[str, ...] = ()
    fit_from: int | None = None


@dataclass(frozen=True)
class Catalog:
    history_start: date
    instruments: tuple[Instrument, ...]
    series: tuple[Series, ...]
    companies: tuple[Company, ...] = ()


def load_catalog(path: Path = CATALOG_PATH) -> Catalog:
    raw = tomllib.loads(path.read_text())
    catalog = Catalog(
        history_start=date.fromisoformat(raw["history_start"]),
        instruments=tuple(
            Instrument(**{**r, "nearby_series": tuple(r.get("nearby_series", ()))})
            for r in raw["instruments"]
        ),
        series=tuple(Series(**r) for r in raw["series"]),
        companies=tuple(
            Company(**{**r, "impairments": tuple(r.get("impairments", ()))})
            for r in raw.get("companies", [])
        ),
    )
    for label, keys in (
        ("instrument", [i.symbol for i in catalog.instruments]),
        ("series", [s.series_id for s in catalog.series]),
        ("company", [c.ticker for c in catalog.companies]),
    ):
        duplicates = {k for k in keys if keys.count(k) > 1}
        if duplicates:
            raise ValueError(f"duplicate {label} in catalog: {sorted(duplicates)}")
    known = {s.series_id for s in catalog.series}
    for inst in catalog.instruments:
        if inst.spot_series and inst.spot_series not in known:
            raise ValueError(f"{inst.symbol}: unknown spot_series {inst.spot_series}")
        if bool(inst.spot_series) != bool(inst.spot_tolerance):
            raise ValueError(f"{inst.symbol}: set spot_series and spot_tolerance together")
        if (inst.asset_class == "future") != bool(inst.expiry_rule):
            raise ValueError(f"{inst.symbol}: futures, and only futures, need an expiry_rule")
        if inst.expiry_rule and inst.expiry_rule not in EXPIRY_RULES:
            raise ValueError(f"{inst.symbol}: unknown expiry_rule {inst.expiry_rule}")
        if inst.contract_symbol is not None:
            if not inst.expiry_rule or "{code}" not in inst.contract_symbol:
                raise ValueError(f"{inst.symbol}: contract_symbol needs an expiry_rule and "
                                 "a {code} placeholder")
            if inst.curve_months < 3:
                raise ValueError(f"{inst.symbol}: curve_months must be at least 3")
        elif inst.curve_months or inst.nearby_series:
            raise ValueError(f"{inst.symbol}: curve_months and nearby_series need a "
                             "contract_symbol")
        for sid in inst.nearby_series:
            if sid not in known:
                raise ValueError(f"{inst.symbol}: unknown nearby_series {sid}")
    symbols = {i.symbol for i in catalog.instruments}
    for c in catalog.companies:
        if c.benchmark not in symbols:
            raise ValueError(f"{c.ticker}: unknown benchmark {c.benchmark}")
        if c.kind not in COMPANY_KINDS:
            raise ValueError(f"{c.ticker}: kind must be one of {COMPANY_KINDS}")
        if c.kind == "producer" and c.unit not in PRODUCTION_UNITS:
            raise ValueError(f"{c.ticker}: production unit must be one of {PRODUCTION_UNITS}")
        if c.kind == "lng" and not c.fit_from:
            raise ValueError(f"{c.ticker}: an LNG exporter needs fit_from")
        if c.ticker in symbols:
            raise ValueError(f"{c.ticker}: also an instrument symbol")
    for s in catalog.series:
        if s.frequency not in {"daily", "weekly", "monthly"}:
            raise ValueError(f"{s.series_id}: unknown frequency {s.frequency}")
        if s.workbook and s.frequency != "weekly":
            raise ValueError(f"{s.series_id}: workbooks hold weekly series only")
        if s.ended is not None and not isinstance(s.ended, date):
            raise ValueError(f"{s.series_id}: ended must be a date, like 2024-04-05")
    return catalog
