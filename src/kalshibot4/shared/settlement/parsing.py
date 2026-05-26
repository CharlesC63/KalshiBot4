"""Kalshi weather market ticker + title parser.

Extracted from KB3's `SettlementIntelligence.parse_kalshi_market_structure`
so that the Kalshi client (which needs `TICKER_PREFIX_TO_ICAO` for market
discovery) can import from here without pulling numpy/scipy.

Ticker patterns accepted (case-insensitive):
  `[KX]HIGH{CITY}-{DATE}-T{THRESHOLD}`   — threshold market (above/below in title)
  `[KX]HIGH{CITY}-{DATE}-B{MIDPOINT}`    — bracket market (1°F range around midpoint)
  `[KX]LOW{CITY}-...` — same, for low-temp markets
where `DATE` is either `YYMMMDD` (`26APR16`) or `YYYYMMDD`.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum

logger = logging.getLogger(__name__)


class ComparisonType(StrEnum):
    """How the market settles relative to the threshold."""

    ABOVE = "ABOVE"
    BELOW = "BELOW"
    RANGE = "RANGE"


class SettlementSource(StrEnum):
    """Where Kalshi pulls the official settlement number."""

    NWS_CLI = "NWS_CLI"
    NWS_HOURLY = "NWS_HOURLY"


@dataclass
class MarketStructure:
    """Parsed shape of a Kalshi weather market."""

    threshold_f: float
    comparison: ComparisonType
    settlement_source: SettlementSource = SettlementSource.NWS_CLI
    station_icao: str = ""
    target_date: date | None = None
    market_type: str = "high_temp"
    threshold_upper_f: float | None = None


CITY_TO_ICAO: dict[str, str] = {
    "nyc": "KNYC", "new york": "KNYC", "central park": "KNYC",
    "chicago": "KMDW", "midway": "KMDW", "mdw": "KMDW",
    "houston": "KHOU", "hobby": "KHOU", "hou": "KHOU",
    "phoenix": "KPHX", "phx": "KPHX",
    "dallas": "KDFW", "dfw": "KDFW",
    "denver": "KDEN", "den": "KDEN",
    "atlanta": "KATL", "atl": "KATL",
    "los angeles": "KLAX", "la": "KLAX", "lax": "KLAX",
    "san francisco": "KSFO", "sf": "KSFO", "sfo": "KSFO",
    "miami": "KMIA", "mia": "KMIA",
    "boston": "KBOS", "bos": "KBOS",
    "seattle": "KSEA", "sea": "KSEA",
    "washington": "KDCA", "dc": "KDCA", "dca": "KDCA",
    "minneapolis": "KMSP", "msp": "KMSP",
    "las vegas": "KLAS", "vegas": "KLAS", "las": "KLAS",
}  # fmt: skip

TICKER_PREFIX_TO_ICAO: dict[str, str] = {
    "HIGHNY": "KNYC", "LOWNY": "KNYC",
    "HIGHCHI": "KMDW", "LOWCHI": "KMDW",
    "HIGHHOU": "KHOU", "LOWHOU": "KHOU",
    "HIGHPHX": "KPHX", "LOWPHX": "KPHX",
    "HIGHDAL": "KDFW", "LOWDAL": "KDFW",
    "HIGHDEN": "KDEN", "LOWDEN": "KDEN",
    "HIGHATL": "KATL", "LOWATL": "KATL",
    "HIGHLAX": "KLAX", "LOWLAX": "KLAX",
    "HIGHSFO": "KSFO", "LOWSFO": "KSFO",
    "HIGHMIA": "KMIA", "LOWMIA": "KMIA",
    "HIGHPHIL": "KPHL", "LOWPHIL": "KPHL",
    "HIGHBOS": "KBOS", "LOWBOS": "KBOS",
    "HIGHSEA": "KSEA", "LOWSEA": "KSEA",
    "HIGHDCA": "KDCA", "LOWDCA": "KDCA",
    "HIGHMSP": "KMSP", "LOWMSP": "KMSP",
    "HIGHLAS": "KLAS", "LOWLAS": "KLAS",
}  # fmt: skip

STATION_TIMEZONE: dict[str, str] = {
    "KNYC": "America/New_York",
    "KMDW": "America/Chicago",
    "KHOU": "America/Chicago",
    "KPHX": "America/Phoenix",
    "KDFW": "America/Chicago",
    "KDEN": "America/Denver",
    "KATL": "America/New_York",
    "KLAX": "America/Los_Angeles",
    "KSFO": "America/Los_Angeles",
    "KMIA": "America/New_York",
    "KBOS": "America/New_York",
    "KSEA": "America/Los_Angeles",
    "KDCA": "America/New_York",
    "KMSP": "America/Chicago",
    "KLAS": "America/Los_Angeles",
}

_TICKER_RE = re.compile(
    r"(?:KX)?(HIGH|LOW)(\w+)-(\d{2}[A-Z]{3}\d{2}|\d{8})-([TB])(\d+(?:\.\d+)?)",
)
_TITLE_TEMP_RE = re.compile(r"(\d+)\s*(?:°?\s*f|degrees?\s*(?:fahrenheit)?)")
_TITLE_DATE_RE = re.compile(r"on\s+(\w+\s+\d{1,2}(?:,?\s*\d{4})?)")


def parse_kalshi_market_structure(ticker: str, title: str = "") -> MarketStructure:
    """Parse ticker (primary) + title (fallback) into a `MarketStructure`.

    Ticker is strongly preferred — it encodes threshold, date, and city
    unambiguously. The title is only consulted for `T`-type markets to
    disambiguate ABOVE vs BELOW (the ticker doesn't encode direction).
    """
    ticker_up = (ticker or "").upper()
    title_lower = (title or "").lower()

    threshold_f = 0.0
    threshold_upper_f: float | None = None
    comparison = ComparisonType.ABOVE
    station_icao = ""
    market_type = "high_temp"
    target_date: date | None = None

    m = _TICKER_RE.match(ticker_up)
    if m:
        hl, city_code, date_str, strike_type, threshold_str = m.groups()
        market_type = "high_temp" if hl == "HIGH" else "low_temp"

        if strike_type == "B":
            comparison = ComparisonType.RANGE
            midpoint = float(threshold_str)
            threshold_f = midpoint - 0.5
            threshold_upper_f = midpoint + 0.5
        else:
            threshold_f = float(threshold_str)
            threshold_int = str(int(threshold_f))
            raw_title = title or ""
            if f"<{threshold_int}" in raw_title:
                comparison = ComparisonType.BELOW
            elif f">{threshold_int}" in raw_title:
                comparison = ComparisonType.ABOVE
            elif "<" in raw_title:
                comparison = ComparisonType.BELOW
            elif ">" in raw_title:
                comparison = ComparisonType.ABOVE
            else:
                comparison = ComparisonType.ABOVE if hl == "HIGH" else ComparisonType.BELOW
                logger.warning(
                    "T-type market %s has no </> in title %r; defaulting to %s",
                    ticker,
                    raw_title,
                    comparison.value,
                )

        station_icao = TICKER_PREFIX_TO_ICAO.get(hl + city_code, "")
        target_date = _parse_ticker_date(date_str)

    if threshold_f == 0.0 and title_lower:
        temp_match = _TITLE_TEMP_RE.search(title_lower)
        if temp_match:
            threshold_f = float(temp_match.group(1))

        if any(w in title_lower for w in ("exceed", "above", "over", "higher", "high")):
            comparison = ComparisonType.ABOVE
            market_type = "high_temp"
        elif any(w in title_lower for w in ("below", "under", "lower", "low")):
            comparison = ComparisonType.BELOW
            market_type = "low_temp"
        elif "between" in title_lower or "range" in title_lower:
            comparison = ComparisonType.RANGE

        if not station_icao:
            for city_key, icao in CITY_TO_ICAO.items():
                if city_key in title_lower:
                    station_icao = icao
                    break

        if target_date is None:
            date_match = _TITLE_DATE_RE.search(title_lower)
            if date_match:
                target_date = _parse_title_date(date_match.group(1).strip())

    return MarketStructure(
        threshold_f=threshold_f,
        comparison=comparison,
        settlement_source=SettlementSource.NWS_CLI,
        station_icao=station_icao,
        target_date=target_date,
        market_type=market_type,
        threshold_upper_f=threshold_upper_f,
    )


def _parse_ticker_date(date_str: str) -> date | None:
    try:
        if len(date_str) == 8:
            return date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
        # FIX-A (kb4_p1): Kalshi 7-char ticker dates are YYMMMDD (e.g. 26MAY01 = 2026-05-01).
        # Old format string %d%b%y mis-parsed as DDMMMYY -> 2001-05-26. %y maps 00-68 -> 2000-2068.
        return datetime.strptime(date_str, "%y%b%d").date()
    except (ValueError, IndexError):
        return None


def _parse_title_date(text: str) -> date | None:
    for fmt in ("%B %d, %Y", "%B %d %Y", "%b %d, %Y", "%b %d %Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None
