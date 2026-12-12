"""Adzuna job search, exposed to the model as a LangChain tool.

The tool never raises. Rate limits, timeouts and bad country codes come back as
`{"ok": False, "error": ...}` so the fetch node can record them and carry on
instead of killing the run.
"""

from __future__ import annotations

import os
import threading
import time

import requests
from langchain_core.tools import tool

ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
MIN_INTERVAL = float(os.getenv("ADZUNA_MIN_INTERVAL_SECONDS", "2.5"))
MAX_REQUESTS_PER_RUN = int(os.getenv("ADZUNA_MAX_REQUESTS_PER_RUN", "20"))
MAX_RESULTS_PER_PAGE = 50
DESCRIPTION_CHARS = 1500
RETRYABLE_STATUS = {429, 500, 502, 503, 504}

_lock = threading.Lock()
_last_call = 0.0
_requests_made = 0


def reset_usage() -> None:
    global _requests_made
    _requests_made = 0


def requests_made() -> int:
    return _requests_made


def _as_bool(value) -> bool:
    # Adzuna sends 0/1 as well as true/false, and bool("0") is True.
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def _compact(item: dict) -> dict:
    return {
        "id": str(item.get("id", "")),
        "title": item.get("title", ""),
        "company": (item.get("company") or {}).get("display_name", ""),
        "location": (item.get("location") or {}).get("display_name", ""),
        "created": item.get("created", ""),
        "description": (item.get("description") or "")[:DESCRIPTION_CHARS],
        "salary_min": item.get("salary_min"),
        "salary_max": item.get("salary_max"),
        "salary_is_predicted": _as_bool(item.get("salary_is_predicted")),
        "category": (item.get("category") or {}).get("label", ""),
        "contract_time": item.get("contract_time", ""),
        "url": item.get("redirect_url", ""),
    }


def _failure(error: str) -> dict:
    return {"ok": False, "error": error, "available": 0, "postings": []}


@tool
def search_jobs(
    query: str,
    location: str,
    country_code: str,
    max_days_old: int = 30,
    page: int = 1,
    results_per_page: int = 50,
) -> dict:
    """Search live job postings on Adzuna.

    Args:
        query: keywords to match, such as a job title.
        location: place to search, such as a city or "City, State".
        country_code: Adzuna two-letter country code, such as in, gb or us.
        max_days_old: only return postings newer than this many days.
        page: 1-based page of results.
        results_per_page: postings per page, capped at 50.
    """
    global _last_call, _requests_made

    app_id = os.getenv("ADZUNA_APP_ID")
    app_key = os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return _failure("ADZUNA_APP_ID and ADZUNA_APP_KEY are not set")

    if _requests_made >= MAX_REQUESTS_PER_RUN:
        return _failure(f"request budget of {MAX_REQUESTS_PER_RUN} calls for this run is used up")

    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": query,
        "where": location,
        "max_days_old": max(1, min(int(max_days_old), 365)),
        "results_per_page": max(1, min(int(results_per_page), MAX_RESULTS_PER_PAGE)),
        "sort_by": "date",
        "content-type": "application/json",
    }
    url = ADZUNA_URL.format(country=(country_code or "").strip().lower(), page=max(1, int(page)))

    last_error = ""
    for attempt in range(3):
        with _lock:
            wait = _last_call + MIN_INTERVAL - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _last_call = time.monotonic()
            _requests_made += 1
        try:
            response = requests.get(url, params=params, timeout=20)
        except requests.RequestException as exc:
            last_error = f"network error: {exc}"
        else:
            if response.status_code == 200:
                payload = response.json()
                postings = [_compact(item) for item in payload.get("results", [])]
                return {
                    "ok": True,
                    "error": "",
                    "available": payload.get("count", len(postings)),
                    "page": max(1, int(page)),
                    "postings": postings,
                }
            last_error = f"HTTP {response.status_code}: {response.text[:200]}"
            if response.status_code not in RETRYABLE_STATUS:
                return _failure(last_error)
        if attempt < 2:
            time.sleep(3 * (attempt + 1))
    return _failure(last_error)
