"""Financial facts from SEC filings.

Company facts: one request per company to the XBRL API on data.sec.gov returns every
fact it has tagged in its 10-K and 10-Q filings, but only totals, never a figure broken
down by product. Only the tags the model uses are kept. Each filing's value is stored as
its own row, so a later restatement of the same period sits beside the original.

Earnings releases: the 8-Ks that report results, with the time each was accepted, from
the list of the company's filings on data.sec.gov, which needs no contact either.

Filing facts: the latest 10-K's own XBRL file, from the SEC archive, which also holds
figures broken down by one dimension, such as revenue and production by product. The
archive requires a contact in the request, so this runs only when SEC_CONTACT is set.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from datetime import date

import requests

from ..config import Company
from .http import TIMEOUT

URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{name}"
# Figures broken down by product in the 10-K: sales and production.
FILING_TAGS = {"RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
               "ProvedDevelopedAndUndevelopedReservesProduction"}
XBRLI = "{http://www.xbrl.org/2003/instance}"
XBRLDI = "{http://xbrl.org/2006/xbrldi}"
# The SEC asks automated clients to name themselves, and its archive of full filings
# also wants a contact email. The contact is read from the environment, never stored
# in the code; without it, only the company-facts API is used.
USER_AGENT = "commodities-research-platform"
CONTACT_ENV = "SEC_CONTACT"


def user_agent() -> str:
    contact = os.environ.get(CONTACT_ENV, "").strip()
    return f"{USER_AGENT} {contact}" if contact else USER_AGENT


def has_contact() -> bool:
    return bool(os.environ.get(CONTACT_ENV, "").strip())
FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}
BASE_TAGS = {
    "Revenues", "OperatingIncomeLoss", "DepreciationDepletionAndAmortization",
    "ProductionTaxExpense", "InterestPaidNet", "IncomeTaxExpenseBenefit",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    "NetIncomeLoss", "ProfitLoss", "NetIncomeLossAttributableToNoncontrollingInterest",
    "WeightedAverageNumberOfDilutedSharesOutstanding", "EarningsPerShareDiluted",
    "PaymentsOfDividendsCommonStock", "LongTermDebt", "LongTermDebtNoncurrent",
    "LongTermDebtCurrent", "DebtCurrent", "CashAndCashEquivalentsAtCarryingValue",
    "ProvedDevelopedAndUndevelopedReserveProductionEnergy", "EntityCommonStockSharesOutstanding",
    "MinorityInterest", "EntityPublicFloat", "PaymentsOfDividends",
}


def tags(company: Company) -> set[str]:
    named = {company.revenue, company.capex, *company.impairments}
    named |= {t for t in (company.hedges_in_revenue, company.hedges_in_costs) if t}
    return BASE_TAGS | named


def fetch(session: requests.Session, company: Company) -> dict:
    response = session.get(URL.format(cik=company.cik), timeout=TIMEOUT,
                           headers={"User-Agent": user_agent()})
    response.raise_for_status()
    return response.json()


def parse(payload: dict, company: Company) -> list[dict]:
    """One row per fact and filing, for the tags the model uses."""
    if int(payload.get("cik", -1)) != company.cik:
        raise ValueError(f"{company.ticker}: expected CIK {company.cik}, got {payload.get('cik')}")
    wanted = tags(company)
    rows: dict[str, dict] = {}
    for taxonomy, facts in payload["facts"].items():
        for tag, fact in facts.items():
            if tag not in wanted:
                continue
            for unit, values in fact["units"].items():
                for v in values:
                    if v.get("form") not in FORMS:
                        continue
                    start = v.get("start")
                    key = f"{taxonomy}:{tag}:{unit}:{start or ''}:{v['end']}:{v['accn']}"
                    rows[key] = {
                        "fact_key": key, "val": float(v["val"]), "taxonomy": taxonomy,
                        "tag": tag, "unit": unit, "period_start": start,
                        "period_end": v["end"], "form": v["form"],
                        "fiscal_year": v.get("fy"), "fiscal_period": v.get("fp"),
                        "accn": v["accn"], "filed": v["filed"],
                    }
    if not rows:
        raise ValueError(f"{company.ticker}: no facts for the model's tags")
    return list(rows.values())


def _get(session: requests.Session, url: str) -> requests.Response:
    response = session.get(url, timeout=TIMEOUT, headers={"User-Agent": user_agent()})
    response.raise_for_status()
    return response


def latest_10k(submissions: dict) -> tuple[str, str]:
    """(accession number, filing date) of the company's latest 10-K."""
    recent = submissions["filings"]["recent"]
    found = [(filed, accn) for form, accn, filed in zip(
        recent["form"], recent["accessionNumber"], recent["filingDate"], strict=True)
        if form == "10-K"]
    if not found:
        raise ValueError("no 10-K among the company's recent filings")
    filed, accn = max(found)
    return accn, filed


def fetch_submissions(session: requests.Session, company: Company) -> dict:
    return _get(session, SUBMISSIONS_URL.format(cik=company.cik)).json()


def parse_releases(submissions: dict, company: Company) -> list[dict]:
    """Every 8-K among the recent filings that reports results of operations (item 2.02):
    the earnings releases, and the trading updates some companies file before them."""
    if int(submissions.get("cik", -1)) != company.cik:
        raise ValueError(f"{company.ticker}: expected CIK {company.cik}, "
                         f"got {submissions.get('cik')}")
    recent = submissions["filings"]["recent"]
    rows = [
        {"accn": accn, "filing_date": filed, "accepted_at": accepted, "items": items}
        for form, accn, filed, accepted, items in zip(
            recent["form"], recent["accessionNumber"], recent["filingDate"],
            recent["acceptanceDateTime"], recent["items"], strict=True)
        if form == "8-K" and "2.02" in items.split(",")
    ]
    if not rows:
        raise ValueError(f"{company.ticker}: no 8-K with results of operations")
    return rows


def fetch_filing(session: requests.Session, company: Company) -> tuple[bytes, str, str]:
    """The latest 10-K's XBRL instance, with its accession number and filing date."""
    if not has_contact():
        raise ValueError(f"set {CONTACT_ENV}: the SEC archive requires a contact")
    accn, filed = latest_10k(fetch_submissions(session, company))
    folder = accn.replace("-", "")
    index = _get(session, ARCHIVE_URL.format(cik=company.cik, folder=folder,
                                             name="index.json")).json()
    names = [i["name"] for i in index["directory"]["item"] if i["name"].endswith("_htm.xml")]
    if len(names) != 1:
        raise ValueError(f"{company.ticker}: expected one XBRL instance in {accn}, "
                         f"found {len(names)}")
    content = _get(session, ARCHIVE_URL.format(cik=company.cik, folder=folder,
                                               name=names[0])).content
    return content, accn, filed


def parse_filing(content: bytes, company: Company, accn: str, filed: str) -> list[dict]:
    """Full-year facts for FILING_TAGS with at most one dimension (axis and member)."""
    root = ET.fromstring(content)
    contexts = {}
    for c in root.iter(XBRLI + "context"):
        period = c.find(XBRLI + "period")
        start, end = period.findtext(XBRLI + "startDate"), period.findtext(XBRLI + "endDate")
        members = [(m.get("dimension", "").split(":")[-1], (m.text or "").split(":")[-1])
                   for m in c.iter(XBRLDI + "explicitMember")]
        typed = list(c.iter(XBRLDI + "typedMember"))
        if start and end and len(members) <= 1 and not typed:
            contexts[c.get("id")] = (start, end, *(members[0] if members else ("", "")))
    units = {u.get("id"): "/".join((m.text or "").split(":")[-1]
                                   for m in u.iter(XBRLI + "measure"))
             for u in root.iter(XBRLI + "unit")}
    rows: dict[str, dict] = {}
    for el in root:
        tag = el.tag.split("}")[-1]
        context = contexts.get(el.get("contextRef"))
        if tag not in FILING_TAGS or context is None or not (el.text or "").strip():
            continue
        start, end, axis, member = context
        if not 350 <= (date.fromisoformat(end) - date.fromisoformat(start)).days <= 380:
            continue
        unit = units.get(el.get("unitRef"), "")
        key = f"{tag}:{unit}:{start}:{end}:{axis}:{member}:{accn}"
        rows[key] = {"fact_key": key, "val": float(el.text), "tag": tag, "unit": unit,
                     "axis": axis, "member": member, "period_start": start,
                     "period_end": end, "accn": accn, "filed": filed}
    if not rows:
        raise ValueError(f"{company.ticker}: no product figures in {accn}")
    return list(rows.values())


def load_filing(session: requests.Session, company: Company) -> list[dict]:
    content, accn, filed = fetch_filing(session, company)
    return parse_filing(content, company, accn, filed)
