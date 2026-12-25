from __future__ import annotations

"""European Central Bank PAY public payment-fraud statistics.

This endpoint exposes one specifically defined ECB series: fraudulent credit
transfer value, sent by the payer's PSP, reported in EUR millions. It is not
the same measure as UNODC recorded offences or FBI IC3 complaints.
"""

import csv
import threading
from datetime import datetime, timezone
from io import StringIO
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from urllib.parse import urlencode


ECB_SERIES_BASE_URL = "https://data-api.ecb.europa.eu/service/data/PAY"

# ECB PAY's SDMX dimensions are:
# FREQ.REF_AREA.COUNT_AREA.TYP_TRNSCTN.RL_TRNSCTN.FRD_TYP.TRANSFORMATION.UNIT_MEASURE
# The country series use explicit ISO-2 reference-area codes. The SDMX OR
# operator (+) requests these country series together in one valid query.
ECB_FREQUENCY = "H"
ECB_SERIES_SUFFIX = "W0.CT0.1.F.N.EUR"
ECB_DATASET_URL = "https://data.ecb.europa.eu/data/datasets/PAY"
ECB_API_DOCS = "https://data.ecb.europa.eu/help/api/overview"
CACHE_TTL_SECONDS = 6 * 60 * 60

# PAY reference-area codes use ISO alpha-2 for country areas. B0 and U2 are
# EU/euro-area aggregates and are deliberately not placed on country polygons.
REF_AREA = {
    "AT": ("AUT", "Austria"), "BE": ("BEL", "Belgium"),
    "BG": ("BGR", "Bulgaria"), "HR": ("HRV", "Croatia"),
    "CY": ("CYP", "Cyprus"), "CZ": ("CZE", "Czechia"),
    "DK": ("DNK", "Denmark"), "EE": ("EST", "Estonia"),
    "FI": ("FIN", "Finland"), "FR": ("FRA", "France"),
    "DE": ("DEU", "Germany"), "GR": ("GRC", "Greece"),
    "HU": ("HUN", "Hungary"), "IE": ("IRL", "Ireland"),
    "IT": ("ITA", "Italy"), "LV": ("LVA", "Latvia"),
    "LT": ("LTU", "Lithuania"), "LU": ("LUX", "Luxembourg"),
    "MT": ("MLT", "Malta"), "NL": ("NLD", "Netherlands"),
    "PL": ("POL", "Poland"), "PT": ("PRT", "Portugal"),
    "RO": ("ROU", "Romania"), "SK": ("SVK", "Slovakia"),
    "SI": ("SVN", "Slovenia"), "ES": ("ESP", "Spain"),
    "SE": ("SWE", "Sweden"),
}

_cache_lock = threading.Lock()
_cache: tuple[float, dict] | None = None


class ECBDataUnavailable(RuntimeError):
    """Raised when the ECB public dataset cannot be fetched or parsed."""


def get_ecb_payment_fraud() -> dict:
    global _cache
    now = monotonic()
    with _cache_lock:
        if _cache and now - _cache[0] < CACHE_TTL_SECONDS:
            return _cache[1]

    reference_areas = "+".join(sorted(REF_AREA))
    series_key = f"{ECB_FREQUENCY}.{reference_areas}.{ECB_SERIES_SUFFIX}"
    query = urlencode({
        "format": "csvdata",
        "lastNObservations": "1",
        "detail": "dataonly",
    })
    url = f"{ECB_SERIES_BASE_URL}/{series_key}?{query}"
    request = Request(
        url,
        headers={
            "Accept": "text/csv",
            "User-Agent": "FraudShield-AI-Public-Intelligence/1.0",
        },
    )

    try:
        with urlopen(request, timeout=25) as response:
            raw = response.read().decode("utf-8-sig")
        reader = csv.DictReader(StringIO(raw))
        if not reader.fieldnames:
            raise ECBDataUnavailable("ECB returned an empty CSV response.")

        rows_by_area: dict[str, dict] = {}
        for row in reader:
            area = (row.get("REF_AREA") or "").strip().upper()
            if not area and row.get("KEY"):
                parts = row["KEY"].split(".")
                area = parts[1].upper() if len(parts) > 1 else ""
            if area not in REF_AREA:
                continue

            raw_value = row.get("OBS_VALUE")
            try:
                value = float(raw_value) if raw_value not in (None, "") else None
            except (TypeError, ValueError):
                value = None
            if value is None:
                continue

            iso3, country = REF_AREA[area]
            period = row.get("TIME_PERIOD") or row.get("TIME") or ""
            observation = {
                "iso3": iso3,
                "country": country,
                "value": value,
                "period": period,
                "year": int(period[:4]) if period[:4].isdigit() else None,
                "unit": "EUR million",
                "status": "reported",
                "reference_area": area,
                "series_key": row.get("KEY"),
            }
            previous = rows_by_area.get(area)
            if previous is None or period > previous["period"]:
                rows_by_area[area] = observation

        if not rows_by_area:
            raise ECBDataUnavailable(
                "ECB returned no rows for the selected fraudulent credit-transfer series. "
                "Check the series key or public data availability."
            )

        result = {
            "source": "European Central Bank (ECB)",
            "dataset": "PAY · Payments transactions (key indicators, including fraud data)",
            "source_url": ECB_DATASET_URL,
            "api_url": url,
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "indicator": "Fraudulent credit transfers sent by the payer's PSP",
            "unit": "EUR million",
            "frequency": "Half-yearly",
            "counterpart_area": "World",
            "reference_areas_returned": len(rows_by_area),
            "countries": sorted(rows_by_area.values(), key=lambda item: item["country"]),
            "methodology_note": (
                "This is the reported value of fraudulent credit transfers sent by the payer's "
                "payment service provider, in EUR millions. It is not a count of offences, "
                "a per-capita rate, or the same measure as UNODC or IC3."
            ),
            "limitations": [
                "The ECB PAY dataset is based on national data collected and compiled by EU national central banks.",
                "Coverage is European reference areas, not all countries worldwide.",
                "The latest observations may be provisional and subject to revision.",
                "EU/euro-area aggregates are not plotted as separate country polygons.",
            ],
            "cache_ttl_seconds": CACHE_TTL_SECONDS,
        }
        with _cache_lock:
            _cache = (monotonic(), result)
        return result

    except ECBDataUnavailable:
        raise
    except (HTTPError, URLError, TimeoutError, OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ECBDataUnavailable(
            "The ECB PAY public data service could not be reached or parsed."
        ) from exc
