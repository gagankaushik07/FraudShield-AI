from __future__ import annotations

"""Public country-level fraud intelligence sourced from UNODC.

This module only exposes published criminal-justice statistics. It does not
ingest synthetic PaySim records or authorized live financial transactions.
"""

import json
import threading
from datetime import datetime, timezone
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin
from urllib.request import Request, urlopen


UNODC_BASE = "https://data.unodc.org/api/dataset/v1/reports/other-crime/data"
UNODC_REPORT_URL = "https://data.unodc.org/datareport/other-crime"
UNODC_API_DOCS = "https://data.unodc.org/api/dataset"
UNODC_SOURCE_NAME = "United Nations Office on Drugs and Crime (UNODC)"
DATA_START_YEAR = 2003
DATA_END_YEAR = 2024
CACHE_TTL_SECONDS = 6 * 60 * 60
MAX_PAGES = 10

CATEGORIES = {
    "fraud": "Fraud",
    "cyber_fraud": "Fraud: Cyber-related (Cy)",
}
UNITS = {
    "count": "Counts",
    "rate": "Rate per 100,000 population",
}

_cache: dict[str, tuple[float, dict]] = {}
_cache_lock = threading.Lock()


class PublicDataUnavailable(RuntimeError):
    """Raised when a public source cannot be reached or parsed."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _as_float(value):
    if value is None or value == "":
        return None
    try:
        number = float(value)
        return number if number == number and abs(number) != float("inf") else None
    except (TypeError, ValueError):
        return None


def _fetch_unit(unit_key: str) -> dict:
    if unit_key not in UNITS:
        raise ValueError("Unsupported UNODC measurement unit.")

    now = monotonic()
    with _cache_lock:
        cached = _cache.get(unit_key)
        if cached and now - cached[0] < CACHE_TTL_SECONDS:
            return cached[1]

    params = [
        ("category[]", CATEGORIES["fraud"]),
        ("category[]", CATEGORIES["cyber_fraud"]),
        ("unitofmeasurement", UNITS[unit_key]),
        ("year_start", str(DATA_START_YEAR)),
        ("year_end", str(DATA_END_YEAR)),
        ("limit", "10000"),
    ]
    next_url = UNODC_BASE + "?" + urlencode(params)
    observations = []
    visited = set()

    try:
        for _ in range(MAX_PAGES):
            if not next_url or next_url in visited:
                break
            visited.add(next_url)

            request = Request(
                next_url,
                headers={
                    "Accept": "application/json",
                    "User-Agent": "FraudShield-AI-Public-Intelligence/1.0",
                },
            )
            with urlopen(request, timeout=22) as response:
                payload = json.loads(response.read().decode("utf-8"))

            if isinstance(payload, dict) and payload.get("error"):
                message = payload["error"].get("message", "UNODC returned an error.")
                raise PublicDataUnavailable(str(message))

            rows = payload.get("data", []) if isinstance(payload, dict) else []
            if not isinstance(rows, list):
                raise PublicDataUnavailable("UNODC returned an unexpected data format.")

            observations.extend(row for row in rows if isinstance(row, dict))
            meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
            next_url = urljoin(UNODC_BASE, meta.get("next")) if meta.get("next") else None
            if not next_url:
                break

        result = {
            "unit_key": unit_key,
            "unit": UNITS[unit_key],
            "observations": observations,
            "retrieved_at": _utc_now(),
            "source": UNODC_SOURCE_NAME,
            "source_url": UNODC_REPORT_URL,
            "api_url": UNODC_API_DOCS,
            "cache_ttl_seconds": CACHE_TTL_SECONDS,
        }

        if not observations:
            raise PublicDataUnavailable("UNODC returned no observations for the selected report.")

        with _cache_lock:
            _cache[unit_key] = (monotonic(), result)

        return result

    except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise PublicDataUnavailable(
            "The UNODC public data service could not be reached. Please try again later."
        ) from exc


def _record(row: dict) -> dict | None:
    iso3 = str(row.get("iso3_code") or "").upper()
    if len(iso3) != 3 or not iso3.isalpha():
        return None

    category = str(row.get("category") or "")
    category_key = next(
        (key for key, label in CATEGORIES.items() if label == category),
        None,
    )
    if not category_key:
        return None

    try:
        year = int(row.get("year"))
    except (TypeError, ValueError):
        return None

    value = _as_float(row.get("value"))
    value_str = row.get("value_str")
    status = "reported" if value is not None else (
        "suppressed" if value_str not in (None, "") else "not_reported"
    )

    return {
        "iso3": iso3,
        "country": row.get("country"),
        "category": category_key,
        "category_label": category,
        "year": year,
        "unit": row.get("unitofmeasurement"),
        "value": value,
        "value_str": str(value_str) if value_str not in (None, "") else None,
        "status": status,
        "footnote": row.get("footnote"),
        "source_detail": row.get("source"),
    }


def _normalised_records(unit_key: str) -> tuple[dict, list[dict]]:
    source = _fetch_unit(unit_key)
    rows = [record for item in source["observations"] if (record := _record(item))]
    return source, rows


def get_global_map_data(indicator: str = "fraud", unit: str = "rate", year: str = "latest") -> dict:
    if indicator not in CATEGORIES:
        raise ValueError("indicator must be 'fraud' or 'cyber_fraud'.")
    if unit not in UNITS:
        raise ValueError("unit must be 'rate' or 'count'.")

    source, rows = _normalised_records(unit)
    filtered = [row for row in rows if row["category"] == indicator]

    selected_year = None
    if year != "latest":
        try:
            selected_year = int(year)
        except (TypeError, ValueError) as exc:
            raise ValueError("year must be 'latest' or a year from 2003 to 2024.") from exc
        if selected_year < DATA_START_YEAR or selected_year > DATA_END_YEAR:
            raise ValueError("year must be between 2003 and 2024.")

    by_country: dict[str, list[dict]] = {}
    for row in filtered:
        if selected_year is not None and row["year"] != selected_year:
            continue
        by_country.setdefault(row["iso3"], []).append(row)

    features = []
    years = []
    for iso3, country_rows in by_country.items():
        country_rows.sort(key=lambda item: item["year"])
        available = [row for row in country_rows if row["status"] != "not_reported"]
        selected = (available[-1] if available else country_rows[-1]) if selected_year is None else (
            next((row for row in country_rows if row["year"] == selected_year), None)
        )
        if not selected:
            continue
        years.append(selected["year"])
        features.append({
            "iso3": iso3,
            "country": selected["country"],
            "value": selected["value"],
            "value_str": selected["value_str"],
            "status": selected["status"],
            "year": selected["year"],
            "unit": selected["unit"],
            "footnote": selected["footnote"],
            "source_detail": selected["source_detail"],
        })

    reported = [item for item in features if item["value"] is not None]
    latest_years = sorted(set(years))
    return {
        "indicator": indicator,
        "indicator_label": CATEGORIES[indicator],
        "unit": UNITS[unit],
        "year": selected_year if selected_year is not None else "latest_available_per_country",
        "latest_year_in_result": max(latest_years) if latest_years else None,
        "countries_with_observations": len(features),
        "countries_with_numeric_values": len(reported),
        "countries": features,
        "source": source["source"],
        "source_url": source["source_url"],
        "api_url": source["api_url"],
        "retrieved_at": source["retrieved_at"],
        "cache_ttl_seconds": source["cache_ttl_seconds"],
        "reporting_note": (
            "Latest available year is selected independently for each country; "
            "reference years can differ."
            if selected_year is None
            else f"Only observations for {selected_year} are included. Missing or suppressed values are not treated as zero."
        ),
        "limitations": [
            "These are officially reported offences, not a real-time feed of ongoing fraud transactions.",
            "National definitions, reporting coverage and law-enforcement recording practices differ.",
            "Reported counts do not measure all fraud that occurred; under-reporting is possible.",
            "A missing or suppressed value is not zero.",
        ],
    }


def get_country_profile(iso3: str) -> dict:
    code = str(iso3 or "").upper()
    if len(code) != 3 or not code.isalpha():
        raise ValueError("Country must be an ISO 3166-1 alpha-3 code.")

    rate_source, rate_rows = _normalised_records("rate")
    count_source, count_rows = _normalised_records("count")

    rate_rows = [row for row in rate_rows if row["iso3"] == code]
    count_rows = [row for row in count_rows if row["iso3"] == code]
    all_rows = rate_rows + count_rows
    country_name = next((row["country"] for row in all_rows if row.get("country")), None)
    if not all_rows:
        return {
            "iso3": code,
            "country": None,
            "available": False,
            "message": "No UNODC observation is currently available for this ISO-3 country code.",
            "source": UNODC_SOURCE_NAME,
            "source_url": UNODC_REPORT_URL,
            "retrieved_at": max(rate_source["retrieved_at"], count_source["retrieved_at"]),
        }

    def series(rows: list[dict], category: str) -> list[dict]:
        return [
            {
                "year": row["year"],
                "value": row["value"],
                "value_str": row["value_str"],
                "status": row["status"],
                "unit": row["unit"],
                "footnote": row["footnote"],
                "source_detail": row["source_detail"],
            }
            for row in sorted(rows, key=lambda item: item["year"])
            if row["category"] == category
        ]

    def latest(rows: list[dict], category: str) -> dict | None:
        items = [row for row in rows if row["category"] == category and row["status"] != "not_reported"]
        if not items:
            items = [row for row in rows if row["category"] == category]
        if not items:
            return None
        return max(items, key=lambda item: item["year"])

    latest_values = {}
    for category, label in CATEGORIES.items():
        count_item = latest(count_rows, category)
        rate_item = latest(rate_rows, category)
        latest_values[category] = {
            "label": label,
            "count": count_item,
            "rate_per_100k": rate_item,
        }

    return {
        "iso3": code,
        "country": country_name,
        "available": True,
        "indicators": latest_values,
        "history": {
            category: {
                "count": series(count_rows, category),
                "rate_per_100k": series(rate_rows, category),
            }
            for category in CATEGORIES
        },
        "source": UNODC_SOURCE_NAME,
        "source_url": UNODC_REPORT_URL,
        "api_url": UNODC_API_DOCS,
        "retrieved_at": max(rate_source["retrieved_at"], count_source["retrieved_at"]),
        "limitations": [
            "These observations describe offences recorded and reported by national authorities.",
            "The data is historical and periodically updated, not live transaction surveillance.",
            "Fraud and cyber-related fraud are shown as separate UNODC categories; they are not added together.",
            "Counts and rates are not directly interchangeable. Rate values are per 100,000 population.",
            "Suppressed values and absent observations are preserved as unavailable, not converted to zero.",
        ],
    }


def get_coverage() -> dict:
    source, rows = _normalised_records("rate")
    coverage = {}
    for row in rows:
        entry = coverage.setdefault(row["iso3"], {
            "iso3": row["iso3"],
            "country": row["country"],
            "indicators": {},
        })
        indicator_years = entry["indicators"].setdefault(row["category"], [])
        if row["year"] not in indicator_years:
            indicator_years.append(row["year"])

    countries = []
    for entry in coverage.values():
        entry["indicators"] = {
            key: sorted(value) for key, value in entry["indicators"].items()
        }
        countries.append(entry)

    countries.sort(key=lambda item: (item["country"] or item["iso3"]).casefold())
    return {
        "source": source["source"],
        "source_url": source["source_url"],
        "api_url": source["api_url"],
        "retrieved_at": source["retrieved_at"],
        "available_years": list(range(DATA_START_YEAR, DATA_END_YEAR + 1)),
        "country_count": len(countries),
        "countries": countries,
        "note": "Coverage reflects observations present in the UNODC report, not every country or territory in the world.",
    }
