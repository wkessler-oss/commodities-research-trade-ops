"""Shared HTTP session with retries and a timeout."""

from __future__ import annotations

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

TIMEOUT = 45
# The platform names itself rather than posing as a browser. Since December 2026 EIA's
# servers refuse a bare "Mozilla/5.0", and Yahoo refuses the requests library's default.
USER_AGENT = "commodities-research-platform/0.1 (+https://github.com)"


def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=4, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = USER_AGENT
    return session


def get(session: requests.Session, url: str, **params: object) -> requests.Response:
    response = session.get(url, params=params, timeout=TIMEOUT)
    response.raise_for_status()
    return response
