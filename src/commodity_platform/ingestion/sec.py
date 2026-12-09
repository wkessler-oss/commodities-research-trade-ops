"""Financial facts from SEC filings: the XBRL company-facts API on data.sec.gov.

One request per company returns every fact it has tagged in its 10-K and 10-Q filings.
Only the tags the model uses are kept. Each filing's value is stored as its own row, so
a later restatement of the same period sits beside the original instead of replacing it.
"""

from __future__ import annotations

import os

import requests

from ..config import Company
from .http import TIMEOUT

URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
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
    "MinorityInterest", "EntityPublicFloat",
}


def tags(company: Company) -> set[str]:
    named = {company.revenue, company.capex, *company.impairments}
    if company.hedges_in_revenue:
        named.add(company.hedges_in_revenue)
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

