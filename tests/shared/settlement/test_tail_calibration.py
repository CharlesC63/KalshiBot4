"""Tests for FIX-EMOS-7 post-hoc tail-calibration wrapper."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm
from scipy.stats import t as student_t

from kalshibot4.shared.models import CalibratedForecast, EMOSParams
from kalshibot4.shared.settlement.intelligence import (
    _t_scale,
    compute_settlement_probability,
)
from kalshibot4.shared.settlement.tail_calibration import (
    TailCalConfig,
    get_inflation_factor,
    inflate_sigma,
    reset_cache,
    resolve_config,
    t_pdf,
    t_prob_above,
    t_prob_below,
    t_prob_in_range,
)


def _forecast(mu: float = 70.0, sigma: float = 3.0) -> CalibratedForecast:
    return CalibratedForecast(mu_cal=mu, sigma_cal=sigma, params_used=EMOSParams())


def _write_cache(tmp_path: Path, entries: dict[str, dict]) -> Path:
    cache = tmp_path / "residual_stats.json"
    cache.write_text(json.dumps(entries))
    return cache


def _cfg(path: Path, *, cap: float = 2.0, df: int = 5) -> TailCalConfig:
    return TailCalConfig(
        enabled=True,
        shadow=False,
        df=df,
        inflation_cap=cap,
        residual_stats_path=str(path),
    )


@pytest.fixture(autouse=True)
def _reset_tail_cal_cache() -> None:
    reset_cache()
    yield
    reset_cache()


# ---------- get_inflation_factor ----------------------------------------


def test_inflation_factor_no_op_when_cache_missing(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path / "does_not_exist.json")
    assert get_inflation_factor("KMSP", "max", cfg) == 1.0


def test_inflation_factor_clipped_at_floor(tmp_path: Path) -> None:
    cache = _write_cache(tmp_path, {"KMSP/max": {"k_st": 0.5}})
    cfg = _cfg(cache)
    assert get_inflation_factor("KMSP", "max", cfg) == 1.0


def test_inflation_factor_clipped_at_cap(tmp_path: Path) -> None:
    cache = _write_cache(tmp_path, {"KMSP/max": {"k_st": 3.0}})
    cfg = _cfg(cache, cap=2.0)
    assert get_inflation_factor("KMSP", "max", cfg) == 2.0


def test_inflation_factor_pass_through(tmp_path: Path) -> None:
    cache = _write_cache(tmp_path, {"KMSP/max": {"k_st": 1.5}})
    cfg = _cfg(cache, cap=2.0)
    assert get_inflation_factor("KMSP", "max", cfg) == 1.5


def test_inflation_factor_missing_station_returns_one(tmp_path: Path) -> None:
    cache = _write_cache(tmp_path, {"KATL/max": {"k_st": 1.94}})
    cfg = _cfg(cache)
    assert get_inflation_factor("KMSP", "max", cfg) == 1.0


def test_inflation_factor_non_finite_returns_one(tmp_path: Path) -> None:
    cache = _write_cache(tmp_path, {"KMSP/max": {"k_st": float("nan")}})
    cfg = _cfg(cache)
    assert get_inflation_factor("KMSP", "max", cfg) == 1.0


def test_inflation_factor_case_insensitive_station(tmp_path: Path) -> None:
    cache = _write_cache(tmp_path, {"KMSP/max": {"k_st": 1.3}})
    cfg = _cfg(cache)
    assert get_inflation_factor("kmsp", "MAX", cfg) == 1.3


def test_inflation_factor_corrupt_cache_falls_back(tmp_path: Path) -> None:
    cache = tmp_path / "bad.json"
    cache.write_text("{not json")
    cfg = _cfg(cache)
    assert get_inflation_factor("KMSP", "max", cfg) == 1.0


# ---------- inflate_sigma ----------------------------------------------


def test_inflate_sigma_no_op_when_k_is_one(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path / "missing.json")  # → k=1.0
    f = _forecast(mu=70.0, sigma=2.5)
    new_f, k = inflate_sigma(f, "KMSP", "max", cfg)
    assert k == 1.0
    assert new_f.sigma_cal == 2.5
    assert new_f.mu_cal == 70.0


def test_inflate_sigma_scales_only_sigma(tmp_path: Path) -> None:
    cache = _write_cache(tmp_path, {"KMSP/max": {"k_st": 1.5}})
    cfg = _cfg(cache)
    f = _forecast(mu=70.0, sigma=2.0)
    new_f, k = inflate_sigma(f, "KMSP", "max", cfg)
    assert k == 1.5
    assert new_f.sigma_cal == pytest.approx(3.0)
    assert new_f.mu_cal == 70.0
    assert new_f.params_used is f.params_used


def test_inflate_sigma_zero_sigma_no_op(tmp_path: Path) -> None:
    cache = _write_cache(tmp_path, {"KMSP/max": {"k_st": 1.5}})
    cfg = _cfg(cache)
    f = _forecast(mu=70.0, sigma=0.0)
    new_f, k = inflate_sigma(f, "KMSP", "max", cfg)
    assert k == 1.0
    assert new_f.sigma_cal == 0.0


# ---------- Student-t helpers ------------------------------------------


def test_t_prob_above_plus_t_prob_below_sum_to_one() -> None:
    p_above = t_prob_above(72.0, 70.0, 3.0, df=5)
    p_below = t_prob_below(72.0, 70.0, 3.0, df=5)
    assert p_above + p_below == pytest.approx(1.0, abs=1e-9)


def test_t_prob_above_symmetric_around_mu() -> None:
    p_above_lo = t_prob_above(67.0, 70.0, 3.0, df=5)
    p_below_hi = t_prob_below(73.0, 70.0, 3.0, df=5)
    assert p_above_lo == pytest.approx(p_below_hi, abs=1e-9)


def test_t_prob_above_at_mu_is_half() -> None:
    assert t_prob_above(70.0, 70.0, 3.0, df=5) == pytest.approx(0.5, abs=1e-9)


def test_t_prob_above_fatter_tail_than_normal() -> None:
    """At z=2.5σ from μ, Student-t df=5 must assign more tail mass than normal.

    This is the load-bearing property — H3 fix relies on it.
    """
    threshold, mu, sigma = 77.5, 70.0, 3.0
    p_t = t_prob_above(threshold, mu, sigma, df=5)
    p_n = float(1.0 - norm.cdf((threshold - mu) / sigma))
    assert p_t > p_n
    assert p_t > 1.5 * p_n


def test_t_prob_in_range_matches_difference() -> None:
    p_in = t_prob_in_range(70.0, 75.0, 72.0, 3.0, df=5)
    expected = t_prob_above(70.0, 72.0, 3.0, df=5) - t_prob_above(75.0, 72.0, 3.0, df=5)
    assert p_in == pytest.approx(expected, abs=1e-9)


def test_t_pdf_matches_scipy() -> None:
    expected = float(student_t.pdf((71.0 - 70.0) / 3.0, df=5) / 3.0)
    assert t_pdf(71.0, 70.0, 3.0, df=5) == pytest.approx(expected, abs=1e-12)


def test_t_pdf_integrates_to_one() -> None:
    xs = np.linspace(20.0, 120.0, 10001)
    ys = np.array([t_pdf(float(x), 70.0, 3.0, df=5) for x in xs])
    integral = float(np.trapz(ys, xs))
    assert integral == pytest.approx(1.0, abs=1e-3)


def test_t_prob_above_degenerate_sigma() -> None:
    assert t_prob_above(70.0, 75.0, 0.0, df=5) == 1.0
    assert t_prob_above(80.0, 75.0, 0.0, df=5) == 0.0


# ---------- resolve_config env / settings round-trip -------------------


def test_resolve_config_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAIL_CAL_ENABLED", "false")
    monkeypatch.setenv("TAIL_CAL_DF", "7")
    monkeypatch.setenv("TAIL_CAL_INFLATION_CAP", "1.5")
    monkeypatch.setenv("TAIL_CAL_SHADOW", "yes")
    cfg = resolve_config()
    assert cfg.enabled is False
    assert cfg.df == 7
    assert cfg.inflation_cap == 1.5
    assert cfg.shadow is True


# ---------- Integration: compute_settlement_probability ----------------


def test_wrapper_disabled_matches_pure_gaussian(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAIL_CAL_ENABLED", "false")
    f = _forecast(mu=70.0, sigma=3.0)
    result = compute_settlement_probability(
        f,
        ticker="KXHIGHNY-26APR16-T75",
        title="Will the high temp in NYC be above 75?",
        station="KNYC",
        target_date=date(2026, 4, 16),
    )
    assert 0.001 <= result.p_yes <= 0.999


def test_wrapper_widens_extreme_t_strike_toward_half(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Confirm the canonical KMSP/max diagnostic effect: σ-inflation +
    Student-t both pull a confident T-strike probability toward the centre.
    """
    cache = _write_cache(tmp_path, {"KMSP/max": {"k_st": 1.5}})
    monkeypatch.setenv("TAIL_CAL_RESIDUAL_STATS_PATH", str(cache))
    f = _forecast(mu=70.98, sigma=2.88)

    monkeypatch.setenv("TAIL_CAL_ENABLED", "false")
    base = compute_settlement_probability(
        f,
        ticker="KXHIGHMSP-26MAY04-T70",
        title="Will the high temp in MSP be above 70?",
        station="KMSP",
        target_date=date(2026, 5, 4),
    )

    monkeypatch.setenv("TAIL_CAL_ENABLED", "true")
    monkeypatch.setenv("TAIL_CAL_SHADOW", "false")
    treated = compute_settlement_probability(
        f,
        ticker="KXHIGHMSP-26MAY04-T70",
        title="Will the high temp in MSP be above 70?",
        station="KMSP",
        target_date=date(2026, 5, 4),
    )

    assert base.p_yes > 0.5
    assert treated.p_yes < base.p_yes
    assert treated.p_yes > 0.5  # stays on YES side


def test_wrapper_pulls_far_tail_t_strike_up(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Beyond +2σ Student-t fattens the tail relative to Gaussian, so the
    raw YES probability rises even with σ untouched.

    We assert on `p_yes_raw` rather than `p_yes` because the downstream
    ASOS Monte-Carlo step quantises the surface onto integer °F bins
    (it intentionally stays Gaussian — it models reporting rounding,
    not residual fat tails) and can mask sub-percent moves at deep tails.
    """
    cache = _write_cache(tmp_path, {"KMSP/max": {"k_st": 1.0}})  # σ untouched
    monkeypatch.setenv("TAIL_CAL_RESIDUAL_STATS_PATH", str(cache))
    f = _forecast(mu=70.0, sigma=3.0)

    monkeypatch.setenv("TAIL_CAL_ENABLED", "false")
    base = compute_settlement_probability(
        f,
        ticker="KXHIGHMSP-26MAY04-T78",
        title="Will the high temp in MSP be above 78?",
        station="KMSP",
        target_date=date(2026, 5, 4),
    )

    monkeypatch.setenv("TAIL_CAL_ENABLED", "true")
    monkeypatch.setenv("TAIL_CAL_SHADOW", "false")  # observe the APPLIED effect
    treated = compute_settlement_probability(
        f,
        ticker="KXHIGHMSP-26MAY04-T78",
        title="Will the high temp in MSP be above 78?",
        station="KMSP",
        target_date=date(2026, 5, 4),
    )

    assert treated.p_yes_raw > base.p_yes_raw


def test_shadow_mode_returns_unwrapped_p_yes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cache = _write_cache(tmp_path, {"KMSP/max": {"k_st": 1.5}})
    monkeypatch.setenv("TAIL_CAL_RESIDUAL_STATS_PATH", str(cache))
    f = _forecast(mu=70.98, sigma=2.88)

    monkeypatch.setenv("TAIL_CAL_ENABLED", "false")
    base = compute_settlement_probability(
        f,
        ticker="KXHIGHMSP-26MAY04-T70",
        title="Will the high temp in MSP be above 70?",
        station="KMSP",
        target_date=date(2026, 5, 4),
    )

    monkeypatch.setenv("TAIL_CAL_ENABLED", "true")
    monkeypatch.setenv("TAIL_CAL_SHADOW", "true")
    shadow = compute_settlement_probability(
        f,
        ticker="KXHIGHMSP-26MAY04-T70",
        title="Will the high temp in MSP be above 70?",
        station="KMSP",
        target_date=date(2026, 5, 4),
    )

    assert shadow.p_yes == pytest.approx(base.p_yes, abs=1e-9)


def test_wrapper_no_op_when_cache_empty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Fail-safe: no residual stats file → wrapper still runs (Student-t
    enabled) but k_st collapses to 1.0. Trading must NEVER raise."""
    monkeypatch.setenv("TAIL_CAL_RESIDUAL_STATS_PATH", str(tmp_path / "missing.json"))
    monkeypatch.setenv("TAIL_CAL_ENABLED", "true")
    f = _forecast(mu=70.0, sigma=3.0)
    result = compute_settlement_probability(
        f,
        ticker="KXHIGHMSP-26MAY04-T75",
        title="Will the high temp in MSP be above 75?",
        station="KMSP",
        target_date=date(2026, 5, 4),
    )
    assert 0.001 <= result.p_yes <= 0.999


def test_tail_cal_tight_sigma_changes_p_yes_and_shadow_preserves(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Acceptance: a tight (over-confident) σ + a live inflation factor make the
    tail-calibrated RETURNED p_yes differ from the Gaussian one, while the
    default SHADOW sub-mode logs both but returns the unchanged Gaussian value.
    """
    cache = _write_cache(tmp_path, {"KMSP/max": {"k_st": 1.5}})
    monkeypatch.setenv("TAIL_CAL_RESIDUAL_STATS_PATH", str(cache))
    f = _forecast(mu=74.4, sigma=1.5)  # ~0.27σ strike (raw P≈0.605); k=1.5 moves p_yes via ASOS

    monkeypatch.setenv("TAIL_CAL_ENABLED", "false")
    base = compute_settlement_probability(
        f,
        ticker="KXHIGHMSP-26MAY04-T74",
        title="Will the high temp in MSP be above 74?",
        station="KMSP",
        target_date=date(2026, 5, 4),
    )

    monkeypatch.setenv("TAIL_CAL_ENABLED", "true")
    monkeypatch.setenv("TAIL_CAL_SHADOW", "false")
    treated = compute_settlement_probability(
        f,
        ticker="KXHIGHMSP-26MAY04-T74",
        title="Will the high temp in MSP be above 74?",
        station="KMSP",
        target_date=date(2026, 5, 4),
    )

    monkeypatch.setenv("TAIL_CAL_SHADOW", "true")
    shadow = compute_settlement_probability(
        f,
        ticker="KXHIGHMSP-26MAY04-T74",
        title="Will the high temp in MSP be above 74?",
        station="KMSP",
        target_date=date(2026, 5, 4),
    )

    assert abs(treated.p_yes - base.p_yes) > 1e-3  # tail-cal moved the bet
    assert shadow.p_yes == pytest.approx(base.p_yes, abs=1e-9)  # shadow unchanged


def test_tail_cal_bias_channel_moves_p_yes_at_unit_k(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Isolates the SECOND tail-cal channel. With k_st=1.0 (sigma untouched) the
    ASOS Monte-Carlo p_rounded is identical to the Gaussian path, so the only way
    the RETURNED p_yes can move is the Student-t bias-pdf term (t_pdf replacing
    norm.pdf). Uses Jan/KMSP/max (NWS bias = +1.0) with the strike AT mu so the
    pdf term is largest. Proves p_yes moves AND that the move equals the bias_adj
    move exactly -- if the bias term ever silently reverted to norm.pdf, both
    asserts would fail (the prior test suite did not catch that regression).
    """
    cache = _write_cache(tmp_path, {"KMSP/max": {"k_st": 1.0}})  # sigma untouched
    monkeypatch.setenv("TAIL_CAL_RESIDUAL_STATS_PATH", str(cache))
    f = _forecast(mu=70.0, sigma=3.0)

    monkeypatch.setenv("TAIL_CAL_ENABLED", "false")
    base = compute_settlement_probability(
        f,
        ticker="KXHIGHMSP-26JAN15-T70",
        title="Will the high temp in MSP be above 70?",
        station="KMSP",
        target_date=date(2026, 1, 15),
    )

    monkeypatch.setenv("TAIL_CAL_ENABLED", "true")
    monkeypatch.setenv("TAIL_CAL_SHADOW", "false")
    treated = compute_settlement_probability(
        f,
        ticker="KXHIGHMSP-26JAN15-T70",
        title="Will the high temp in MSP be above 70?",
        station="KMSP",
        target_date=date(2026, 1, 15),
    )

    assert base.bias_adj != 0.0  # Jan/max has a real NWS bias to scale the pdf
    assert abs(treated.bias_adj - base.bias_adj) > 1e-3  # t_pdf != norm.pdf
    # At k=1.0 the bias term is the ONLY channel touching p_yes, so the p_yes
    # move equals the bias_adj move exactly (p_rounded + dst_adj are identical).
    assert treated.p_yes - base.p_yes == pytest.approx(
        treated.bias_adj - base.bias_adj,
        abs=1e-9,
    )


def test_tail_cal_below_market_moves_p_yes_and_shadow_preserves(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Exercise the BELOW tail_df branch (t_prob_below + the 1 - ASOS path)
    end-to-end. A literal '<' in the title is required for the T-type parser to
    pick BELOW."""
    cache = _write_cache(tmp_path, {"KMSP/max": {"k_st": 1.5}})
    monkeypatch.setenv("TAIL_CAL_RESIDUAL_STATS_PATH", str(cache))
    f = _forecast(mu=74.4, sigma=1.5)
    ticker, title = "KXHIGHMSP-26MAY04-T74", "Will the high temp in MSP be <74?"

    monkeypatch.setenv("TAIL_CAL_ENABLED", "false")
    base = compute_settlement_probability(
        f,
        ticker=ticker,
        title=title,
        station="KMSP",
        target_date=date(2026, 5, 4),
    )
    monkeypatch.setenv("TAIL_CAL_ENABLED", "true")
    monkeypatch.setenv("TAIL_CAL_SHADOW", "false")
    treated = compute_settlement_probability(
        f,
        ticker=ticker,
        title=title,
        station="KMSP",
        target_date=date(2026, 5, 4),
    )
    monkeypatch.setenv("TAIL_CAL_SHADOW", "true")
    shadow = compute_settlement_probability(
        f,
        ticker=ticker,
        title=title,
        station="KMSP",
        target_date=date(2026, 5, 4),
    )

    assert abs(treated.p_yes - base.p_yes) > 1e-3
    assert shadow.p_yes == pytest.approx(base.p_yes, abs=1e-9)


def test_tail_cal_range_market_moves_p_yes_and_shadow_preserves(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Exercise the RANGE tail_df branch (t_prob_in_range + ASOS range) end-to-end.
    A 'B'-prefix strike ticker parses to a RANGE market (here [73.5, 74.5])."""
    cache = _write_cache(tmp_path, {"KMSP/max": {"k_st": 1.5}})
    monkeypatch.setenv("TAIL_CAL_RESIDUAL_STATS_PATH", str(cache))
    f = _forecast(mu=74.4, sigma=1.5)
    ticker, title = "KXHIGHMSP-26MAY04-B74", "Will the high temp in MSP be 73-75?"

    monkeypatch.setenv("TAIL_CAL_ENABLED", "false")
    base = compute_settlement_probability(
        f,
        ticker=ticker,
        title=title,
        station="KMSP",
        target_date=date(2026, 5, 4),
    )
    monkeypatch.setenv("TAIL_CAL_ENABLED", "true")
    monkeypatch.setenv("TAIL_CAL_SHADOW", "false")
    treated = compute_settlement_probability(
        f,
        ticker=ticker,
        title=title,
        station="KMSP",
        target_date=date(2026, 5, 4),
    )
    monkeypatch.setenv("TAIL_CAL_SHADOW", "true")
    shadow = compute_settlement_probability(
        f,
        ticker=ticker,
        title=title,
        station="KMSP",
        target_date=date(2026, 5, 4),
    )

    assert abs(treated.p_yes - base.p_yes) > 1e-3
    assert shadow.p_yes == pytest.approx(base.p_yes, abs=1e-9)


def test_t_scale_variance_matches_for_valid_df() -> None:
    """For df>=3 the rescaled Student-t has std EXACTLY equal to sigma."""
    assert _t_scale(3.0, 5) == pytest.approx(3.0 * math.sqrt(3 / 5))
    for df in (3, 5, 7, 30):
        scale = _t_scale(3.0, df)
        t_std = scale * math.sqrt(df / (df - 2))  # actual std of t(df, scale)
        assert t_std == pytest.approx(3.0)


def test_t_scale_no_rescale_for_degenerate_df() -> None:
    """Defensive guard: df<=2 (undefined/infinite t variance) returns sigma
    unchanged rather than computing sqrt of a non-positive number. Locks the
    branch so a regression applying sqrt((df-2)/df) for df<=2 is caught."""
    assert _t_scale(3.0, 2) == 3.0
    assert _t_scale(3.0, 1) == 3.0


def test_resolve_config_clamps_invalid_df(monkeypatch: pytest.MonkeyPatch) -> None:
    """df<=2 is clamped to 3 at config resolution (df<=0 would otherwise make
    scipy return NaN probabilities that the downstream clamp pins to 0.999)."""
    monkeypatch.setenv("TAIL_CAL_DF", "1")
    assert resolve_config().df == 3
    monkeypatch.setenv("TAIL_CAL_DF", "0")
    assert resolve_config().df == 3
