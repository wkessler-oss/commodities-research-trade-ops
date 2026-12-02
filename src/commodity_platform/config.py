"""Load the instrument and series catalog."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPIRY_RULES = {"wti", "henry_hub", "brent"}  # implemented in rolls.py
CATALOG_PATH = ROOT / "config" / "catalog.toml"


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


@dataclass(frozen=True)
class Catalog:
    history_start: date
    instruments: tuple[Instrument, ...]
    series: tuple[Series, ...]


def load_catalog(path: Path = CATALOG_PATH) -> Catalog:
    raw = tomllib.loads(path.read_text())
    catalog = Catalog(
        history_start=date.fromisoformat(raw["history_start"]),
        instruments=tuple(Instrument(**r) for r in raw["instruments"]),
        series=tuple(Series(**r) for r in raw["series"]),
    )
    for label, keys in (
        ("instrument", [i.symbol for i in catalog.instruments]),
        ("series", [s.series_id for s in catalog.series]),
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
    for s in catalog.series:
        if s.frequency not in {"daily", "weekly", "monthly"}:
            raise ValueError(f"{s.series_id}: unknown frequency {s.frequency}")
        if s.workbook and s.frequency != "weekly":
            raise ValueError(f"{s.series_id}: workbooks hold weekly series only")
    return catalog
