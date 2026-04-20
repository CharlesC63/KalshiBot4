"""Ingestion clients — ensemble forecasts (Open-Meteo Pro), NWS forecast/CLI,
NWS aviationweather METAR, plus legacy Synoptic METAR (removed in PR B).

The NWS aviationweather METAR client (`nws_metar`) is the live METAR source;
Synoptic is kept callable for now so in-flight tests don't break.
"""

from kalshibot4.shared.ingestion.ensemble import (
    EnsembleData,
    GrandEnsemblePDF,
    compute_grand_ensemble_pdf,
    fetch_ensemble,
)
from kalshibot4.shared.ingestion.metar_utils import is_dst_active
from kalshibot4.shared.ingestion.nws import (
    NWS_BIAS_TABLE,
    CLIReport,
    NWSForecast,
    NWSPeriod,
    detect_nws_warm_bias,
    fetch_nws_cli_report,
    fetch_nws_forecast,
    fetch_nws_hourly,
    get_seasonal_correction,
)
from kalshibot4.shared.ingestion.synoptic import (
    fetch_daily_max_min,
    fetch_omo_6hr_max,
    fetch_recent_metars,
)

__all__ = [
    "NWS_BIAS_TABLE",
    "CLIReport",
    "EnsembleData",
    "GrandEnsemblePDF",
    "NWSForecast",
    "NWSPeriod",
    "compute_grand_ensemble_pdf",
    "detect_nws_warm_bias",
    "fetch_daily_max_min",
    "fetch_ensemble",
    "fetch_nws_cli_report",
    "fetch_nws_forecast",
    "fetch_nws_hourly",
    "fetch_omo_6hr_max",
    "fetch_recent_metars",
    "get_seasonal_correction",
    "is_dst_active",
]
