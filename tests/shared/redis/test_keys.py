"""Tests for `shared.redis.keys` — pure key-builder functions."""

from __future__ import annotations

from kalshibot4.shared.redis import keys as K


def test_ensemble_key() -> None:
    assert (
        K.ensemble("KNYC", "max", "2026-04-18") == "ensemble:KNYC:max:2026-04-18"
    )


def test_metar_key() -> None:
    assert K.metar("KNYC") == "metar:KNYC"


def test_emos_params_key() -> None:
    assert K.emos_params("KNYC", "min") == "emos_params:KNYC:min"


def test_alpha_weights_key() -> None:
    assert K.alpha_weights("gumbel_tail_no") == "alpha_weights:gumbel_tail_no"


def test_city_keys() -> None:
    assert K.city_date_brackets("NY", "2026-04-18") == "city_date_brackets:NY:2026-04-18"
    assert K.city_deployed_cents("NY") == "city_deployed_cents:NY"


def test_cooldown_keys() -> None:
    assert K.order_cooldown("KXHIGHNY-T85") == "order_cooldown:KXHIGHNY-T85"
    assert K.exit_cooldown("KXHIGHNY-T85") == "exit_cooldown:KXHIGHNY-T85"


def test_singletons() -> None:
    assert K.TRADES_LOG_KEY == "trades_log"
    assert K.BANKROLL_KEY == "bankroll_cents"
    assert K.ACTIVE_TICKERS_KEY == "active_tickers"
    assert K.TRADES_LOG_CAP == 100
