"""Ingestion clients — ensemble forecasts (Open-Meteo Pro) and NWS.

Synoptic (METAR) lives alongside in `synoptic.py` once task 6 lands.
"""

from kalshibot4.shared.ingestion.ensemble import (
    EnsembleData,
    GrandEnsemblePDF,
    compute_grand_ensemble_pdf,
    fetch_ensemble,
)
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

__all__ = [
    "NWS_BIAS_TABLE",
    "CLIReport",
    "EnsembleData",
    "GrandEnsemblePDF",
    "NWSForecast",
    "NWSPeriod",
    "compute_grand_ensemble_pdf",
    "detect_nws_warm_bias",
    "fetch_ensemble",
    "fetch_nws_cli_report",
    "fetch_nws_forecast",
    "fetch_nws_hourly",
    "get_seasonal_correction",
]
