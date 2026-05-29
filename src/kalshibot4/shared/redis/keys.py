"""Redis key builders and TTLs for KB4.

Keys that cross agent boundaries are enumerated here so producers and
consumers agree on names. TTL constants mirror `shared.config.settings`
but are duplicated here as a named map — tests import from here, and
`settings.REDIS_TTL_*` is the runtime-overridable source of truth.

Key layout (from the 5-agent plan):

| Family                       | Key template                          | Producer      | Consumer            | TTL          |
|------------------------------|---------------------------------------|---------------|---------------------|--------------|
| Calibrated forecast          | ensemble:{station}:{target}           | Agent 1       | Agent 2, Agent 4    | 10 min       |
| METAR history                | metar:{station}                       | Agent 1       | Agent 2, Agent 4    | 10 min       |
| EMOS params                  | emos_params:{station}:{target}        | Agent 3       | Agent 1, Agent 4    | 6.5 h        |
| Alpha weights                | alpha_weights:{signal_id}             | Agent 4, 5    | Agent 2             | 1 day        |
| Trades log (ring buffer)     | trades_log                            | Agent 2       | Agent 5, Agent 1    | ring cap 100 |
| Bankroll / PnL / pause       | bankroll_cents, daily_pnl_cents, ...  | Agent 2       | Agent 2/4/5         | none/daily   |
| City brackets / deploy       | city_date_brackets:{city}:{date}, ... | Agent 2       | Agent 2             | 1 day        |
| Cooldowns                    | order_cooldown:{ticker}, ...          | Agent 2       | Agent 2             | 30-120 s     |
| Active tickers               | active_tickers                        | Agent 1       | Agent 2             | none         |
"""

from __future__ import annotations

TRADES_LOG_CAP = 100

ENSEMBLE_PREFIX = "ensemble:"
METAR_PREFIX = "metar:"
EMOS_PARAMS_PREFIX = "emos_params:"
# Candidate (pre-promotion) v1 params written by Agent 3 (emos_refit). The
# calibration-audit Lambda promotes a candidate to the canonical
# ``emos_params:`` key only after it beats the canonical + naive baseline on
# out-of-sample CRPS. Keeps a failed fit out of production until verified.
EMOS_PARAMS_CANDIDATE_PREFIX = "emos_params_candidate:"
EMOS_PARAMS_V2_PREFIX = "emos_params_v2:"
ALPHA_WEIGHTS_PREFIX = "alpha_weights:"
CITY_BRACKETS_PREFIX = "city_date_brackets:"
CITY_DEPLOYED_PREFIX = "city_deployed_cents:"
# Per-ticker daily-deploy counter (Defense-in-depth, see MAX_COST_PER_TICKER).
TICKER_DEPLOYED_PREFIX = "ticker_deployed_cents:"
ORDER_COOLDOWN_PREFIX = "order_cooldown:"
EXIT_COOLDOWN_PREFIX = "exit_cooldown:"

TRADES_LOG_KEY = "trades_log"
BANKROLL_KEY = "bankroll_cents"
PEAK_BALANCE_KEY = "peak_balance_cents"
# Peak total equity (cash + mark-to-market of open positions). Separate from
# PEAK_BALANCE_KEY (which tracks cash only) so drawdown math reflects *losses*,
# not cash deployed into positions. Introduced with the cash→equity drawdown fix.
PEAK_EQUITY_KEY = "peak_equity_cents"
DAILY_PNL_KEY = "daily_pnl_cents"
WEEKLY_PNL_KEY = "weekly_pnl_cents"
CONSECUTIVE_LOSSES_KEY = "consecutive_losses"
DAILY_DEPLOYED_KEY = "daily_deployed_cents"
PAUSED_UNTIL_KEY = "paused_until"
PENDING_ORDERS_KEY = "pending_orders"
ACTIVE_TICKERS_KEY = "active_tickers"


def ensemble(station: str, target: str, valid_date: str) -> str:
    """Build the per-day calibrated-forecast Redis key.

    ``valid_date`` must be an ISO ``YYYY-MM-DD`` string. Callers thread it
    from ``EnsembleKey.valid_date`` (writer side, via
    ``CalibratedForecast.valid_date``) or ``structure.target_date.isoformat()``
    (reader side, in ``decision_pipeline`` and ``exit_manager``).

    This parameter is intentionally required (no default) — a defaulted
    empty string would silently rebuild the legacy ``ensemble:{station}:{target}``
    key and re-introduce the forecast/market date-mismatch bug from the
    2026-05-26 incident. See ``dev1_audit.md`` §5.
    """
    return f"{ENSEMBLE_PREFIX}{station}:{target}:{valid_date}"


def metar(station: str) -> str:
    return f"{METAR_PREFIX}{station}"


def emos_params(station: str, target: str) -> str:
    return f"{EMOS_PARAMS_PREFIX}{station}:{target}"


def emos_params_candidate(station: str, target: str) -> str:
    return f"{EMOS_PARAMS_CANDIDATE_PREFIX}{station}:{target}"


def emos_params_v2(station: str, target: str) -> str:
    return f"{EMOS_PARAMS_V2_PREFIX}{station}:{target}"


def alpha_weights(signal_id: str) -> str:
    return f"{ALPHA_WEIGHTS_PREFIX}{signal_id}"


def city_date_brackets(city: str, date: str) -> str:
    return f"{CITY_BRACKETS_PREFIX}{city}:{date}"


def city_deployed_cents(city: str) -> str:
    return f"{CITY_DEPLOYED_PREFIX}{city}"


def ticker_deployed_cents(ticker: str) -> str:
    """Per-ticker daily-deploy counter — total cents deployed against `ticker`
    since the last UTC SoD reset. Used by the per-ticker cost cap."""
    return f"{TICKER_DEPLOYED_PREFIX}{ticker}"


def order_cooldown(ticker: str) -> str:
    return f"{ORDER_COOLDOWN_PREFIX}{ticker}"


def exit_cooldown(ticker: str) -> str:
    return f"{EXIT_COOLDOWN_PREFIX}{ticker}"
