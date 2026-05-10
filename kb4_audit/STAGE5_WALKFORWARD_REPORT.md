# Stage 5 — Walk-Forward v1 vs v1.5 Report
_Generated: 2026-05-10T22:54:44Z_

## Comparison structure
* **v1** = the frozen production artifacts at `data/backtest/results/stage1_live_source_d1_refit/params_to_ship/` (1y Open-Meteo multi-model fit; n=189 per pair). READ-ONLY in this stage.
* **v1.5** = refit in-fold on the GEFSv12 5y consolidated parquet (`/home/user/workspace/kb4_5yr_ingestion/artifacts/emos_v1_5_consolidated.parquet`) via `kalshibot4.shared.calibration.v2.seasonal.fit_seasonal` for each fold's training window. Test on the held-out fold window only.
* Both specs predict via `kalshibot4.shared.calibration.v2.seasonal.predict_seasonal` (identical 10-coefficient seasonal NGR), evaluated on the same GEFSv12 ensemble inputs.

**Interpretation note on "v1 fitter on the same in-fold window":** the task language says to use the v1 fitter against the same in-fold training window. However, the Stage 4 validation harness `scripts/backtest/v1_5/validate_v1_5_against_v1.py` proves the v1 fitter and v1.5 fitter both delegate to the SAME `fit_seasonal` and produce byte-identical artifacts on identical data (30/30 PASS, ε=1e-6). Refitting v1 in-fold via `scripts/backtest/section4_gap_emos_fit.py` on the GEFSv12 parquet would therefore reproduce the v1.5 numbers exactly. The only non-degenerate v1 vs v1.5 comparison is **frozen v1 (Open-Meteo-trained) vs in-fold v1.5 (GEFSv12-trained)**. That is what this report tests.

## Folds
| Fold | Train ≤ | Test window | Excludes |
|---|---|---|---|
| 2021_pnw_heat_dome | 2020-12-31 | 2021-06-01 → 2021-08-31 | KDEN, KLAX |
| 2022_tx_heat | 2022-05-31 | 2022-06-01 → 2022-12-31 | — |
| 2023_full_year | 2022-12-31 | 2023-01-01 → 2023-12-31 | — |
| 2024_full_year | 2023-12-31 | 2024-01-01 → 2024-12-31 | — |
| 2025_full_year | 2024-12-31 | 2025-01-01 → 2025-12-31 | — |

KPHL has no v1 reference (NEW station added in v1.5 scope); reported v1.5-only below.

## Per-fold winner per metric (v1 vs v1.5, KPHL excluded)
| Fold | CRPS | Brier | Cov-50% | Cov-80% | Cov-90% | Low-decile 0.0-0.1 |
|---|---|---|---|---|---|---|
| 2021_pnw_heat_dome | v1 | v1.5 | v1 | v1 | v1 | v1 |
| 2022_tx_heat | v1.5 | v1 | v1.5 | v1.5 | v1.5 | v1.5 |
| 2023_full_year | v1.5 | v1 | v1.5 | v1.5 | v1.5 | v1.5 |
| 2024_full_year | v1.5 | v1 | v1.5 | v1.5 | v1.5 | v1.5 |
| 2025_full_year | v1.5 | v1 | v1.5 | v1.5 | v1.5 | v1.5 |

## CRPS per (fold, station, target)
| Fold | Station/target | n_test | CRPS v1 | CRPS v1.5 | Δ (v1 − v1.5) | Winner |
|---|---|---:|---:|---:|---:|---|
| 2021_pnw_heat_dome | KMDW/max | 92 | 2.4172 | 6.1725 | -3.7553 | v1 |
| 2021_pnw_heat_dome | KMDW/min | 92 | 1.4853 | 3.7832 | -2.2979 | v1 |
| 2021_pnw_heat_dome | KMIA/max | 92 | 0.9499 | 2.0113 | -1.0614 | v1 |
| 2021_pnw_heat_dome | KMIA/min | 92 | 2.4342 | 2.0884 | 0.3458 | v1.5 |
| 2021_pnw_heat_dome | KNYC/max | 92 | 4.0600 | 8.2857 | -4.2256 | v1 |
| 2021_pnw_heat_dome | KNYC/min | 92 | 1.1829 | 1.2798 | -0.0968 | v1 |
| 2021_pnw_heat_dome | KPHL/max | 92 | — | 2.8289 | — | v1.5-only |
| 2021_pnw_heat_dome | KPHL/min | 92 | — | 4.0510 | — | v1.5-only |
| 2022_tx_heat | KDEN/max | 214 | 3.2544 | 5.5019 | -2.2475 | v1 |
| 2022_tx_heat | KDEN/min | 214 | 3.4648 | 2.0680 | 1.3968 | v1.5 |
| 2022_tx_heat | KLAX/max | 214 | 3.8726 | 2.7888 | 1.0838 | v1.5 |
| 2022_tx_heat | KLAX/min | 214 | 4.9681 | 2.7246 | 2.2435 | v1.5 |
| 2022_tx_heat | KMDW/max | 214 | 2.7245 | 2.4988 | 0.2257 | v1.5 |
| 2022_tx_heat | KMDW/min | 214 | 1.6805 | 1.8173 | -0.1368 | v1 |
| 2022_tx_heat | KMIA/max | 214 | 2.0006 | 1.1836 | 0.8170 | v1.5 |
| 2022_tx_heat | KMIA/min | 214 | 2.0619 | 1.2819 | 0.7800 | v1.5 |
| 2022_tx_heat | KNYC/max | 214 | 2.5053 | 1.8777 | 0.6276 | v1.5 |
| 2022_tx_heat | KNYC/min | 214 | 2.3366 | 1.3387 | 0.9979 | v1.5 |
| 2022_tx_heat | KPHL/max | 214 | — | 1.8283 | — | v1.5-only |
| 2022_tx_heat | KPHL/min | 214 | — | 1.7824 | — | v1.5-only |
| 2023_full_year | KDEN/max | 365 | 3.3668 | 2.4749 | 0.8919 | v1.5 |
| 2023_full_year | KDEN/min | 365 | 3.0633 | 1.7776 | 1.2857 | v1.5 |
| 2023_full_year | KLAX/max | 365 | 3.3556 | 2.2847 | 1.0709 | v1.5 |
| 2023_full_year | KLAX/min | 365 | 4.8744 | 1.6188 | 3.2557 | v1.5 |
| 2023_full_year | KMDW/max | 365 | 3.1570 | 2.6266 | 0.5304 | v1.5 |
| 2023_full_year | KMDW/min | 365 | 1.7888 | 1.6913 | 0.0975 | v1.5 |
| 2023_full_year | KMIA/max | 365 | 1.7389 | 1.0616 | 0.6774 | v1.5 |
| 2023_full_year | KMIA/min | 365 | 2.1305 | 1.5110 | 0.6196 | v1.5 |
| 2023_full_year | KNYC/max | 365 | 2.7752 | 1.8927 | 0.8826 | v1.5 |
| 2023_full_year | KNYC/min | 365 | 1.9341 | 1.2425 | 0.6916 | v1.5 |
| 2023_full_year | KPHL/max | 365 | — | 1.9085 | — | v1.5-only |
| 2023_full_year | KPHL/min | 365 | — | 1.5059 | — | v1.5-only |
| 2024_full_year | KDEN/max | 366 | 3.0611 | 2.3521 | 0.7090 | v1.5 |
| 2024_full_year | KDEN/min | 366 | 3.2581 | 1.9545 | 1.3036 | v1.5 |
| 2024_full_year | KLAX/max | 366 | 2.9710 | 2.3891 | 0.5819 | v1.5 |
| 2024_full_year | KLAX/min | 366 | 5.2293 | 1.4397 | 3.7896 | v1.5 |
| 2024_full_year | KMDW/max | 366 | 2.2812 | 1.9482 | 0.3329 | v1.5 |
| 2024_full_year | KMDW/min | 366 | 1.8789 | 1.6656 | 0.2133 | v1.5 |
| 2024_full_year | KMIA/max | 366 | 2.0423 | 1.0900 | 0.9524 | v1.5 |
| 2024_full_year | KMIA/min | 366 | 2.0989 | 1.3462 | 0.7527 | v1.5 |
| 2024_full_year | KNYC/max | 366 | 2.4259 | 1.8178 | 0.6082 | v1.5 |
| 2024_full_year | KNYC/min | 366 | 2.0746 | 1.3540 | 0.7206 | v1.5 |
| 2024_full_year | KPHL/max | 366 | — | 1.9046 | — | v1.5-only |
| 2024_full_year | KPHL/min | 366 | — | 1.5770 | — | v1.5-only |
| 2025_full_year | KDEN/max | 365 | 3.6237 | 2.5140 | 1.1096 | v1.5 |
| 2025_full_year | KDEN/min | 365 | 3.2707 | 1.9658 | 1.3049 | v1.5 |
| 2025_full_year | KLAX/max | 365 | 2.5078 | 1.8105 | 0.6973 | v1.5 |
| 2025_full_year | KLAX/min | 365 | 4.5943 | 1.4041 | 3.1902 | v1.5 |
| 2025_full_year | KMDW/max | 365 | 2.7254 | 2.2245 | 0.5010 | v1.5 |
| 2025_full_year | KMDW/min | 365 | 1.9444 | 1.6936 | 0.2508 | v1.5 |
| 2025_full_year | KMIA/max | 365 | 1.9707 | 1.0304 | 0.9403 | v1.5 |
| 2025_full_year | KMIA/min | 365 | 2.2098 | 1.3415 | 0.8683 | v1.5 |
| 2025_full_year | KNYC/max | 365 | 2.6385 | 1.8345 | 0.8040 | v1.5 |
| 2025_full_year | KNYC/min | 365 | 2.0887 | 1.3390 | 0.7498 | v1.5 |
| 2025_full_year | KPHL/max | 365 | — | 2.0416 | — | v1.5-only |
| 2025_full_year | KPHL/min | 365 | — | 1.4714 | — | v1.5-only |

## Brier (overall) per (fold, station, target)
| Fold | Station/target | Brier v1 | Brier v1.5 | Winner |
|---|---|---:|---:|---|
| 2021_pnw_heat_dome | KMDW/max | 0.03941 | 0.00093 | v1.5 |
| 2021_pnw_heat_dome | KMDW/min | 0.06465 | 0.02280 | v1.5 |
| 2021_pnw_heat_dome | KMIA/max | 0.08315 | 0.02836 | v1.5 |
| 2021_pnw_heat_dome | KMIA/min | 0.04225 | 0.06633 | v1 |
| 2021_pnw_heat_dome | KNYC/max | 0.01833 | 0.00026 | v1.5 |
| 2021_pnw_heat_dome | KNYC/min | 0.07728 | 0.11356 | v1 |
| 2021_pnw_heat_dome | KPHL/max | — | 0.03126 | v1.5-only |
| 2021_pnw_heat_dome | KPHL/min | — | 0.00365 | v1.5-only |
| 2022_tx_heat | KDEN/max | 0.07250 | 0.02963 | v1.5 |
| 2022_tx_heat | KDEN/min | 0.05680 | 0.11493 | v1 |
| 2022_tx_heat | KLAX/max | 0.02799 | 0.07680 | v1 |
| 2022_tx_heat | KLAX/min | 0.00906 | 0.04767 | v1 |
| 2022_tx_heat | KMDW/max | 0.04278 | 0.06578 | v1 |
| 2022_tx_heat | KMDW/min | 0.06594 | 0.08253 | v1 |
| 2022_tx_heat | KMIA/max | 0.04398 | 0.05809 | v1 |
| 2022_tx_heat | KMIA/min | 0.05346 | 0.08297 | v1 |
| 2022_tx_heat | KNYC/max | 0.05590 | 0.07591 | v1 |
| 2022_tx_heat | KNYC/min | 0.06200 | 0.08880 | v1 |
| 2022_tx_heat | KPHL/max | — | 0.07685 | v1.5-only |
| 2022_tx_heat | KPHL/min | — | 0.06241 | v1.5-only |
| 2023_full_year | KDEN/max | 0.07111 | 0.06488 | v1.5 |
| 2023_full_year | KDEN/min | 0.06102 | 0.08679 | v1 |
| 2023_full_year | KLAX/max | 0.04627 | 0.07550 | v1 |
| 2023_full_year | KLAX/min | 0.01372 | 0.07810 | v1 |
| 2023_full_year | KMDW/max | 0.04329 | 0.07364 | v1 |
| 2023_full_year | KMDW/min | 0.06584 | 0.08649 | v1 |
| 2023_full_year | KMIA/max | 0.05101 | 0.07484 | v1 |
| 2023_full_year | KMIA/min | 0.04612 | 0.07718 | v1 |
| 2023_full_year | KNYC/max | 0.04629 | 0.09237 | v1 |
| 2023_full_year | KNYC/min | 0.07859 | 0.09401 | v1 |
| 2023_full_year | KPHL/max | — | 0.08828 | v1.5-only |
| 2023_full_year | KPHL/min | — | 0.08123 | v1.5-only |
| 2024_full_year | KDEN/max | 0.07532 | 0.08453 | v1 |
| 2024_full_year | KDEN/min | 0.06293 | 0.08302 | v1 |
| 2024_full_year | KLAX/max | 0.05086 | 0.08340 | v1 |
| 2024_full_year | KLAX/min | 0.00614 | 0.08477 | v1 |
| 2024_full_year | KMDW/max | 0.05758 | 0.08642 | v1 |
| 2024_full_year | KMDW/min | 0.06235 | 0.08127 | v1 |
| 2024_full_year | KMIA/max | 0.05331 | 0.08603 | v1 |
| 2024_full_year | KMIA/min | 0.04463 | 0.08088 | v1 |
| 2024_full_year | KNYC/max | 0.05635 | 0.08701 | v1 |
| 2024_full_year | KNYC/min | 0.07948 | 0.08693 | v1 |
| 2024_full_year | KPHL/max | — | 0.08978 | v1.5-only |
| 2024_full_year | KPHL/min | — | 0.08257 | v1.5-only |
| 2025_full_year | KDEN/max | 0.05948 | 0.09252 | v1 |
| 2025_full_year | KDEN/min | 0.06216 | 0.08026 | v1 |
| 2025_full_year | KLAX/max | 0.05315 | 0.10021 | v1 |
| 2025_full_year | KLAX/min | 0.02157 | 0.07808 | v1 |
| 2025_full_year | KMDW/max | 0.04974 | 0.08730 | v1 |
| 2025_full_year | KMDW/min | 0.06046 | 0.08653 | v1 |
| 2025_full_year | KMIA/max | 0.05898 | 0.10068 | v1 |
| 2025_full_year | KMIA/min | 0.04024 | 0.08684 | v1 |
| 2025_full_year | KNYC/max | 0.06075 | 0.09177 | v1 |
| 2025_full_year | KNYC/min | 0.06799 | 0.08462 | v1 |
| 2025_full_year | KPHL/max | — | 0.08119 | v1.5-only |
| 2025_full_year | KPHL/min | — | 0.08180 | v1.5-only |

## Empirical coverage @ nominal 50%
| Fold | Station/target | v1 emp | v1.5 emp | |v1−50%| | |v1.5−50%| | Closer |
|---|---|---:|---:|---:|---:|---|
| 2021_pnw_heat_dome | KMDW/max | 0.228 | 0.011 | 0.272 | 0.489 | v1 |
| 2021_pnw_heat_dome | KMDW/min | 0.359 | 0.098 | 0.141 | 0.402 | v1 |
| 2021_pnw_heat_dome | KMIA/max | 0.500 | 0.152 | 0.000 | 0.348 | v1 |
| 2021_pnw_heat_dome | KMIA/min | 0.272 | 0.424 | 0.228 | 0.076 | v1.5 |
| 2021_pnw_heat_dome | KNYC/max | 0.109 | 0.000 | 0.391 | 0.500 | v1 |
| 2021_pnw_heat_dome | KNYC/min | 0.435 | 0.696 | 0.065 | 0.196 | v1 |
| 2021_pnw_heat_dome | KPHL/max | — | 0.185 | — | — | v1.5-only |
| 2021_pnw_heat_dome | KPHL/min | — | 0.022 | — | — | v1.5-only |
| 2022_tx_heat | KDEN/max | 0.416 | 0.168 | 0.084 | 0.332 | v1 |
| 2022_tx_heat | KDEN/min | 0.332 | 0.752 | 0.168 | 0.252 | v1 |
| 2022_tx_heat | KLAX/max | 0.178 | 0.500 | 0.322 | 0.000 | v1.5 |
| 2022_tx_heat | KLAX/min | 0.056 | 0.252 | 0.444 | 0.248 | v1.5 |
| 2022_tx_heat | KMDW/max | 0.243 | 0.393 | 0.257 | 0.107 | v1.5 |
| 2022_tx_heat | KMDW/min | 0.369 | 0.491 | 0.131 | 0.009 | v1.5 |
| 2022_tx_heat | KMIA/max | 0.238 | 0.346 | 0.262 | 0.154 | v1.5 |
| 2022_tx_heat | KMIA/min | 0.285 | 0.505 | 0.215 | 0.005 | v1.5 |
| 2022_tx_heat | KNYC/max | 0.336 | 0.453 | 0.164 | 0.047 | v1.5 |
| 2022_tx_heat | KNYC/min | 0.379 | 0.542 | 0.121 | 0.042 | v1.5 |
| 2022_tx_heat | KPHL/max | — | 0.458 | — | — | v1.5-only |
| 2022_tx_heat | KPHL/min | — | 0.364 | — | — | v1.5-only |
| 2023_full_year | KDEN/max | 0.411 | 0.386 | 0.089 | 0.114 | v1 |
| 2023_full_year | KDEN/min | 0.389 | 0.537 | 0.111 | 0.037 | v1.5 |
| 2023_full_year | KLAX/max | 0.266 | 0.471 | 0.234 | 0.029 | v1.5 |
| 2023_full_year | KLAX/min | 0.068 | 0.471 | 0.432 | 0.029 | v1.5 |
| 2023_full_year | KMDW/max | 0.252 | 0.403 | 0.248 | 0.097 | v1.5 |
| 2023_full_year | KMDW/min | 0.395 | 0.526 | 0.105 | 0.026 | v1.5 |
| 2023_full_year | KMIA/max | 0.299 | 0.441 | 0.201 | 0.059 | v1.5 |
| 2023_full_year | KMIA/min | 0.271 | 0.444 | 0.229 | 0.056 | v1.5 |
| 2023_full_year | KNYC/max | 0.255 | 0.545 | 0.245 | 0.045 | v1.5 |
| 2023_full_year | KNYC/min | 0.460 | 0.575 | 0.040 | 0.075 | v1 |
| 2023_full_year | KPHL/max | — | 0.537 | — | — | v1.5-only |
| 2023_full_year | KPHL/min | — | 0.501 | — | — | v1.5-only |
| 2024_full_year | KDEN/max | 0.464 | 0.495 | 0.036 | 0.005 | v1.5 |
| 2024_full_year | KDEN/min | 0.355 | 0.495 | 0.145 | 0.005 | v1.5 |
| 2024_full_year | KLAX/max | 0.295 | 0.516 | 0.205 | 0.016 | v1.5 |
| 2024_full_year | KLAX/min | 0.030 | 0.541 | 0.470 | 0.041 | v1.5 |
| 2024_full_year | KMDW/max | 0.347 | 0.555 | 0.153 | 0.055 | v1.5 |
| 2024_full_year | KMDW/min | 0.355 | 0.514 | 0.145 | 0.014 | v1.5 |
| 2024_full_year | KMIA/max | 0.328 | 0.530 | 0.172 | 0.030 | v1.5 |
| 2024_full_year | KMIA/min | 0.273 | 0.473 | 0.227 | 0.027 | v1.5 |
| 2024_full_year | KNYC/max | 0.317 | 0.514 | 0.183 | 0.014 | v1.5 |
| 2024_full_year | KNYC/min | 0.462 | 0.516 | 0.038 | 0.016 | v1.5 |
| 2024_full_year | KPHL/max | — | 0.552 | — | — | v1.5-only |
| 2024_full_year | KPHL/min | — | 0.486 | — | — | v1.5-only |
| 2025_full_year | KDEN/max | 0.367 | 0.562 | 0.133 | 0.062 | v1.5 |
| 2025_full_year | KDEN/min | 0.362 | 0.474 | 0.138 | 0.026 | v1.5 |
| 2025_full_year | KLAX/max | 0.315 | 0.614 | 0.185 | 0.114 | v1.5 |
| 2025_full_year | KLAX/min | 0.123 | 0.460 | 0.377 | 0.040 | v1.5 |
| 2025_full_year | KMDW/max | 0.296 | 0.537 | 0.204 | 0.037 | v1.5 |
| 2025_full_year | KMDW/min | 0.356 | 0.493 | 0.144 | 0.007 | v1.5 |
| 2025_full_year | KMIA/max | 0.345 | 0.619 | 0.155 | 0.119 | v1.5 |
| 2025_full_year | KMIA/min | 0.230 | 0.501 | 0.270 | 0.001 | v1.5 |
| 2025_full_year | KNYC/max | 0.359 | 0.548 | 0.141 | 0.048 | v1.5 |
| 2025_full_year | KNYC/min | 0.400 | 0.515 | 0.100 | 0.015 | v1.5 |
| 2025_full_year | KPHL/max | — | 0.490 | — | — | v1.5-only |
| 2025_full_year | KPHL/min | — | 0.493 | — | — | v1.5-only |

## Empirical coverage @ nominal 80%
| Fold | Station/target | v1 emp | v1.5 emp | |v1−80%| | |v1.5−80%| | Closer |
|---|---|---:|---:|---:|---:|---|
| 2021_pnw_heat_dome | KMDW/max | 0.413 | 0.011 | 0.387 | 0.789 | v1 |
| 2021_pnw_heat_dome | KMDW/min | 0.652 | 0.424 | 0.148 | 0.376 | v1 |
| 2021_pnw_heat_dome | KMIA/max | 0.717 | 0.478 | 0.083 | 0.322 | v1 |
| 2021_pnw_heat_dome | KMIA/min | 0.435 | 0.750 | 0.365 | 0.050 | v1.5 |
| 2021_pnw_heat_dome | KNYC/max | 0.217 | 0.011 | 0.583 | 0.789 | v1 |
| 2021_pnw_heat_dome | KNYC/min | 0.859 | 0.902 | 0.059 | 0.102 | v1 |
| 2021_pnw_heat_dome | KPHL/max | — | 0.402 | — | — | v1.5-only |
| 2021_pnw_heat_dome | KPHL/min | — | 0.022 | — | — | v1.5-only |
| 2022_tx_heat | KDEN/max | 0.682 | 0.332 | 0.118 | 0.468 | v1 |
| 2022_tx_heat | KDEN/min | 0.575 | 0.953 | 0.225 | 0.153 | v1.5 |
| 2022_tx_heat | KLAX/max | 0.327 | 0.748 | 0.473 | 0.052 | v1.5 |
| 2022_tx_heat | KLAX/min | 0.117 | 0.598 | 0.683 | 0.202 | v1.5 |
| 2022_tx_heat | KMDW/max | 0.453 | 0.664 | 0.347 | 0.136 | v1.5 |
| 2022_tx_heat | KMDW/min | 0.715 | 0.804 | 0.085 | 0.004 | v1.5 |
| 2022_tx_heat | KMIA/max | 0.491 | 0.631 | 0.309 | 0.169 | v1.5 |
| 2022_tx_heat | KMIA/min | 0.556 | 0.776 | 0.244 | 0.024 | v1.5 |
| 2022_tx_heat | KNYC/max | 0.533 | 0.757 | 0.267 | 0.043 | v1.5 |
| 2022_tx_heat | KNYC/min | 0.626 | 0.790 | 0.174 | 0.010 | v1.5 |
| 2022_tx_heat | KPHL/max | — | 0.752 | — | — | v1.5-only |
| 2022_tx_heat | KPHL/min | — | 0.654 | — | — | v1.5-only |
| 2023_full_year | KDEN/max | 0.663 | 0.696 | 0.137 | 0.104 | v1.5 |
| 2023_full_year | KDEN/min | 0.638 | 0.833 | 0.162 | 0.033 | v1.5 |
| 2023_full_year | KLAX/max | 0.455 | 0.770 | 0.345 | 0.030 | v1.5 |
| 2023_full_year | KLAX/min | 0.142 | 0.764 | 0.658 | 0.036 | v1.5 |
| 2023_full_year | KMDW/max | 0.485 | 0.748 | 0.315 | 0.052 | v1.5 |
| 2023_full_year | KMDW/min | 0.677 | 0.789 | 0.123 | 0.011 | v1.5 |
| 2023_full_year | KMIA/max | 0.553 | 0.753 | 0.247 | 0.047 | v1.5 |
| 2023_full_year | KMIA/min | 0.496 | 0.773 | 0.304 | 0.027 | v1.5 |
| 2023_full_year | KNYC/max | 0.518 | 0.841 | 0.282 | 0.041 | v1.5 |
| 2023_full_year | KNYC/min | 0.753 | 0.841 | 0.047 | 0.041 | v1.5 |
| 2023_full_year | KPHL/max | — | 0.844 | — | — | v1.5-only |
| 2023_full_year | KPHL/min | — | 0.795 | — | — | v1.5-only |
| 2024_full_year | KDEN/max | 0.732 | 0.817 | 0.068 | 0.017 | v1.5 |
| 2024_full_year | KDEN/min | 0.617 | 0.770 | 0.183 | 0.030 | v1.5 |
| 2024_full_year | KLAX/max | 0.503 | 0.765 | 0.297 | 0.035 | v1.5 |
| 2024_full_year | KLAX/min | 0.077 | 0.825 | 0.723 | 0.025 | v1.5 |
| 2024_full_year | KMDW/max | 0.568 | 0.866 | 0.232 | 0.066 | v1.5 |
| 2024_full_year | KMDW/min | 0.669 | 0.801 | 0.131 | 0.001 | v1.5 |
| 2024_full_year | KMIA/max | 0.516 | 0.803 | 0.284 | 0.003 | v1.5 |
| 2024_full_year | KMIA/min | 0.505 | 0.811 | 0.295 | 0.011 | v1.5 |
| 2024_full_year | KNYC/max | 0.568 | 0.833 | 0.232 | 0.033 | v1.5 |
| 2024_full_year | KNYC/min | 0.699 | 0.781 | 0.101 | 0.019 | v1.5 |
| 2024_full_year | KPHL/max | — | 0.803 | — | — | v1.5-only |
| 2024_full_year | KPHL/min | — | 0.781 | — | — | v1.5-only |
| 2025_full_year | KDEN/max | 0.671 | 0.789 | 0.129 | 0.011 | v1.5 |
| 2025_full_year | KDEN/min | 0.619 | 0.781 | 0.181 | 0.019 | v1.5 |
| 2025_full_year | KLAX/max | 0.526 | 0.868 | 0.274 | 0.068 | v1.5 |
| 2025_full_year | KLAX/min | 0.192 | 0.819 | 0.608 | 0.019 | v1.5 |
| 2025_full_year | KMDW/max | 0.537 | 0.836 | 0.263 | 0.036 | v1.5 |
| 2025_full_year | KMDW/min | 0.671 | 0.808 | 0.129 | 0.008 | v1.5 |
| 2025_full_year | KMIA/max | 0.518 | 0.844 | 0.282 | 0.044 | v1.5 |
| 2025_full_year | KMIA/min | 0.458 | 0.816 | 0.342 | 0.016 | v1.5 |
| 2025_full_year | KNYC/max | 0.592 | 0.858 | 0.208 | 0.058 | v1.5 |
| 2025_full_year | KNYC/min | 0.696 | 0.786 | 0.104 | 0.014 | v1.5 |
| 2025_full_year | KPHL/max | — | 0.803 | — | — | v1.5-only |
| 2025_full_year | KPHL/min | — | 0.844 | — | — | v1.5-only |

## Empirical coverage @ nominal 90%
| Fold | Station/target | v1 emp | v1.5 emp | |v1−90%| | |v1.5−90%| | Closer |
|---|---|---:|---:|---:|---:|---|
| 2021_pnw_heat_dome | KMDW/max | 0.554 | 0.033 | 0.346 | 0.867 | v1 |
| 2021_pnw_heat_dome | KMDW/min | 0.783 | 0.707 | 0.117 | 0.193 | v1 |
| 2021_pnw_heat_dome | KMIA/max | 0.815 | 0.609 | 0.085 | 0.291 | v1 |
| 2021_pnw_heat_dome | KMIA/min | 0.587 | 0.913 | 0.313 | 0.013 | v1.5 |
| 2021_pnw_heat_dome | KNYC/max | 0.304 | 0.011 | 0.596 | 0.889 | v1 |
| 2021_pnw_heat_dome | KNYC/min | 0.946 | 0.967 | 0.046 | 0.067 | v1 |
| 2021_pnw_heat_dome | KPHL/max | — | 0.478 | — | — | v1.5-only |
| 2021_pnw_heat_dome | KPHL/min | — | 0.022 | — | — | v1.5-only |
| 2022_tx_heat | KDEN/max | 0.752 | 0.402 | 0.148 | 0.498 | v1 |
| 2022_tx_heat | KDEN/min | 0.720 | 0.981 | 0.180 | 0.081 | v1.5 |
| 2022_tx_heat | KLAX/max | 0.388 | 0.794 | 0.512 | 0.106 | v1.5 |
| 2022_tx_heat | KLAX/min | 0.173 | 0.869 | 0.727 | 0.031 | v1.5 |
| 2022_tx_heat | KMDW/max | 0.570 | 0.794 | 0.330 | 0.106 | v1.5 |
| 2022_tx_heat | KMDW/min | 0.846 | 0.902 | 0.054 | 0.002 | v1.5 |
| 2022_tx_heat | KMIA/max | 0.607 | 0.771 | 0.293 | 0.129 | v1.5 |
| 2022_tx_heat | KMIA/min | 0.696 | 0.907 | 0.204 | 0.007 | v1.5 |
| 2022_tx_heat | KNYC/max | 0.668 | 0.879 | 0.232 | 0.021 | v1.5 |
| 2022_tx_heat | KNYC/min | 0.785 | 0.874 | 0.115 | 0.026 | v1.5 |
| 2022_tx_heat | KPHL/max | — | 0.864 | — | — | v1.5-only |
| 2022_tx_heat | KPHL/min | — | 0.799 | — | — | v1.5-only |
| 2023_full_year | KDEN/max | 0.753 | 0.833 | 0.147 | 0.067 | v1.5 |
| 2023_full_year | KDEN/min | 0.764 | 0.923 | 0.136 | 0.023 | v1.5 |
| 2023_full_year | KLAX/max | 0.542 | 0.866 | 0.358 | 0.034 | v1.5 |
| 2023_full_year | KLAX/min | 0.186 | 0.863 | 0.714 | 0.037 | v1.5 |
| 2023_full_year | KMDW/max | 0.564 | 0.858 | 0.336 | 0.042 | v1.5 |
| 2023_full_year | KMDW/min | 0.803 | 0.888 | 0.097 | 0.012 | v1.5 |
| 2023_full_year | KMIA/max | 0.666 | 0.827 | 0.234 | 0.073 | v1.5 |
| 2023_full_year | KMIA/min | 0.611 | 0.866 | 0.289 | 0.034 | v1.5 |
| 2023_full_year | KNYC/max | 0.638 | 0.910 | 0.262 | 0.010 | v1.5 |
| 2023_full_year | KNYC/min | 0.852 | 0.915 | 0.048 | 0.015 | v1.5 |
| 2023_full_year | KPHL/max | — | 0.923 | — | — | v1.5-only |
| 2023_full_year | KPHL/min | — | 0.907 | — | — | v1.5-only |
| 2024_full_year | KDEN/max | 0.811 | 0.896 | 0.089 | 0.004 | v1.5 |
| 2024_full_year | KDEN/min | 0.743 | 0.902 | 0.157 | 0.002 | v1.5 |
| 2024_full_year | KLAX/max | 0.601 | 0.847 | 0.299 | 0.053 | v1.5 |
| 2024_full_year | KLAX/min | 0.112 | 0.929 | 0.788 | 0.029 | v1.5 |
| 2024_full_year | KMDW/max | 0.694 | 0.967 | 0.206 | 0.067 | v1.5 |
| 2024_full_year | KMDW/min | 0.768 | 0.915 | 0.132 | 0.015 | v1.5 |
| 2024_full_year | KMIA/max | 0.585 | 0.880 | 0.315 | 0.020 | v1.5 |
| 2024_full_year | KMIA/min | 0.604 | 0.896 | 0.296 | 0.004 | v1.5 |
| 2024_full_year | KNYC/max | 0.689 | 0.913 | 0.211 | 0.013 | v1.5 |
| 2024_full_year | KNYC/min | 0.814 | 0.877 | 0.086 | 0.023 | v1.5 |
| 2024_full_year | KPHL/max | — | 0.913 | — | — | v1.5-only |
| 2024_full_year | KPHL/min | — | 0.902 | — | — | v1.5-only |
| 2025_full_year | KDEN/max | 0.767 | 0.885 | 0.133 | 0.015 | v1.5 |
| 2025_full_year | KDEN/min | 0.729 | 0.871 | 0.171 | 0.029 | v1.5 |
| 2025_full_year | KLAX/max | 0.625 | 0.918 | 0.275 | 0.018 | v1.5 |
| 2025_full_year | KLAX/min | 0.219 | 0.956 | 0.681 | 0.056 | v1.5 |
| 2025_full_year | KMDW/max | 0.647 | 0.901 | 0.253 | 0.001 | v1.5 |
| 2025_full_year | KMDW/min | 0.816 | 0.910 | 0.084 | 0.010 | v1.5 |
| 2025_full_year | KMIA/max | 0.608 | 0.899 | 0.292 | 0.001 | v1.5 |
| 2025_full_year | KMIA/min | 0.586 | 0.907 | 0.314 | 0.007 | v1.5 |
| 2025_full_year | KNYC/max | 0.685 | 0.926 | 0.215 | 0.026 | v1.5 |
| 2025_full_year | KNYC/min | 0.858 | 0.896 | 0.042 | 0.004 | v1.5 |
| 2025_full_year | KPHL/max | — | 0.893 | — | — | v1.5-only |
| 2025_full_year | KPHL/min | — | 0.915 | — | — | v1.5-only |

## 0.0–0.1 calibration diagnostic
For each (fold, station, target) we count test points whose calibrated forecast CDF at the observation lies in [0.0, 0.1) and report the **mean forecast CDF** within that bucket (a perfectly calibrated model has mean ≈ 0.05). Big departures from 0.05 indicate the model is systematically *under-* or *over-confident* in the lower tail.
| Fold | Station/target | v1 n | v1 mean_p | v1.5 n | v1.5 mean_p | |v1−0.05| | |v1.5−0.05| | Closer |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 2021_pnw_heat_dome | KMDW/max | 44 | 0.0193 | 91 | 0.0025 | 0.0307 | 0.0475 | v1 |
| 2021_pnw_heat_dome | KMDW/min | 23 | 0.0401 | 0 | — | 0.0099 | — | — |
| 2021_pnw_heat_dome | KMIA/max | 20 | 0.0207 | 48 | 0.0349 | 0.0293 | 0.0151 | v1.5 |
| 2021_pnw_heat_dome | KMIA/min | 52 | 0.0300 | 0 | — | 0.0200 | — | — |
| 2021_pnw_heat_dome | KNYC/max | 71 | 0.0131 | 91 | 0.0000 | 0.0369 | 0.0500 | v1 |
| 2021_pnw_heat_dome | KNYC/min | 11 | 0.0604 | 0 | — | 0.0104 | — | — |
| 2021_pnw_heat_dome | KPHL/max | — | — | 54 | 0.0172 | — | 0.0328 | v1.5-only |
| 2021_pnw_heat_dome | KPHL/min | — | — | 1 | 0.0000 | — | 0.0500 | v1.5-only |
| 2022_tx_heat | KDEN/max | 58 | 0.0255 | 134 | 0.0088 | 0.0245 | 0.0412 | v1 |
| 2022_tx_heat | KDEN/min | 71 | 0.0330 | 6 | 0.0610 | 0.0170 | 0.0110 | v1.5 |
| 2022_tx_heat | KLAX/max | 36 | 0.0105 | 50 | 0.0285 | 0.0395 | 0.0215 | v1.5 |
| 2022_tx_heat | KLAX/min | 189 | 0.0073 | 17 | 0.0604 | 0.0427 | 0.0104 | v1.5 |
| 2022_tx_heat | KMDW/max | 65 | 0.0192 | 30 | 0.0374 | 0.0308 | 0.0126 | v1.5 |
| 2022_tx_heat | KMDW/min | 21 | 0.0474 | 6 | 0.0423 | 0.0026 | 0.0077 | v1 |
| 2022_tx_heat | KMIA/max | 101 | 0.0260 | 23 | 0.0368 | 0.0240 | 0.0132 | v1.5 |
| 2022_tx_heat | KMIA/min | 93 | 0.0348 | 15 | 0.0401 | 0.0152 | 0.0099 | v1.5 |
| 2022_tx_heat | KNYC/max | 94 | 0.0267 | 16 | 0.0562 | 0.0233 | 0.0062 | v1.5 |
| 2022_tx_heat | KNYC/min | 75 | 0.0440 | 16 | 0.0367 | 0.0060 | 0.0133 | v1 |
| 2022_tx_heat | KPHL/max | — | — | 14 | 0.0386 | — | 0.0114 | v1.5-only |
| 2022_tx_heat | KPHL/min | — | — | 15 | 0.0508 | — | 0.0008 | v1.5-only |
| 2023_full_year | KDEN/max | 110 | 0.0234 | 55 | 0.0449 | 0.0266 | 0.0051 | v1.5 |
| 2023_full_year | KDEN/min | 100 | 0.0332 | 43 | 0.0490 | 0.0168 | 0.0010 | v1.5 |
| 2023_full_year | KLAX/max | 58 | 0.0128 | 50 | 0.0400 | 0.0372 | 0.0100 | v1.5 |
| 2023_full_year | KLAX/min | 311 | 0.0067 | 68 | 0.0448 | 0.0433 | 0.0052 | v1.5 |
| 2023_full_year | KMDW/max | 131 | 0.0159 | 71 | 0.0404 | 0.0341 | 0.0096 | v1.5 |
| 2023_full_year | KMDW/min | 67 | 0.0361 | 63 | 0.0450 | 0.0139 | 0.0050 | v1.5 |
| 2023_full_year | KMIA/max | 110 | 0.0227 | 33 | 0.0422 | 0.0273 | 0.0078 | v1.5 |
| 2023_full_year | KMIA/min | 167 | 0.0246 | 33 | 0.0395 | 0.0254 | 0.0105 | v1.5 |
| 2023_full_year | KNYC/max | 161 | 0.0247 | 32 | 0.0343 | 0.0253 | 0.0157 | v1.5 |
| 2023_full_year | KNYC/min | 85 | 0.0459 | 33 | 0.0521 | 0.0041 | 0.0021 | v1.5 |
| 2023_full_year | KPHL/max | — | — | 44 | 0.0418 | — | 0.0082 | v1.5-only |
| 2023_full_year | KPHL/min | — | — | 63 | 0.0535 | — | 0.0035 | v1.5-only |
| 2024_full_year | KDEN/max | 86 | 0.0284 | 46 | 0.0335 | 0.0216 | 0.0165 | v1.5 |
| 2024_full_year | KDEN/min | 92 | 0.0299 | 41 | 0.0508 | 0.0201 | 0.0008 | v1.5 |
| 2024_full_year | KLAX/max | 82 | 0.0202 | 69 | 0.0399 | 0.0298 | 0.0101 | v1.5 |
| 2024_full_year | KLAX/min | 338 | 0.0051 | 46 | 0.0495 | 0.0449 | 0.0005 | v1.5 |
| 2024_full_year | KMDW/max | 93 | 0.0247 | 26 | 0.0560 | 0.0253 | 0.0060 | v1.5 |
| 2024_full_year | KMDW/min | 51 | 0.0314 | 40 | 0.0536 | 0.0186 | 0.0036 | v1.5 |
| 2024_full_year | KMIA/max | 171 | 0.0191 | 63 | 0.0375 | 0.0309 | 0.0125 | v1.5 |
| 2024_full_year | KMIA/min | 169 | 0.0241 | 39 | 0.0455 | 0.0259 | 0.0045 | v1.5 |
| 2024_full_year | KNYC/max | 140 | 0.0286 | 23 | 0.0532 | 0.0214 | 0.0032 | v1.5 |
| 2024_full_year | KNYC/min | 97 | 0.0468 | 44 | 0.0515 | 0.0032 | 0.0015 | v1.5 |
| 2024_full_year | KPHL/max | — | — | 44 | 0.0475 | — | 0.0025 | v1.5-only |
| 2024_full_year | KPHL/min | — | — | 42 | 0.0528 | — | 0.0028 | v1.5-only |
| 2025_full_year | KDEN/max | 108 | 0.0244 | 61 | 0.0438 | 0.0256 | 0.0062 | v1.5 |
| 2025_full_year | KDEN/min | 115 | 0.0331 | 59 | 0.0393 | 0.0169 | 0.0107 | v1.5 |
| 2025_full_year | KLAX/max | 54 | 0.0233 | 21 | 0.0337 | 0.0267 | 0.0163 | v1.5 |
| 2025_full_year | KLAX/min | 295 | 0.0050 | 16 | 0.0665 | 0.0450 | 0.0165 | v1.5 |
| 2025_full_year | KMDW/max | 115 | 0.0211 | 36 | 0.0355 | 0.0289 | 0.0145 | v1.5 |
| 2025_full_year | KMDW/min | 48 | 0.0314 | 36 | 0.0544 | 0.0186 | 0.0044 | v1.5 |
| 2025_full_year | KMIA/max | 170 | 0.0230 | 47 | 0.0314 | 0.0270 | 0.0186 | v1.5 |
| 2025_full_year | KMIA/min | 188 | 0.0274 | 46 | 0.0483 | 0.0226 | 0.0017 | v1.5 |
| 2025_full_year | KNYC/max | 142 | 0.0238 | 28 | 0.0350 | 0.0262 | 0.0150 | v1.5 |
| 2025_full_year | KNYC/min | 93 | 0.0508 | 42 | 0.0457 | 0.0008 | 0.0043 | v1 |
| 2025_full_year | KPHL/max | — | — | 41 | 0.0378 | — | 0.0122 | v1.5-only |
| 2025_full_year | KPHL/min | — | — | 32 | 0.0500 | — | 0.0000 | v1.5-only |

## KMIA/max var_intercept peg follow-up (Stage 4 alarm)
Stage 4 flagged `KMIA/max` var_intercept saturated at the OLD-bounds LOWER (0.01) on the full-5y v1.5 fit (fitted value 0.594509, within 0.29% of the floor). The walk-forward harness now lets us answer: does that peg recur on the in-fold refits, and does it produce measurable calibration degradation on hold-out?
| Fold | spec | n_train | n_test | var_intercept | CRPS | cov_90 | low_decile_mean_p |
|---|---|---:|---:|---:|---:|---:|---:|
| 2021_pnw_heat_dome | v1.5 | 100 | 92 | 1.1851 | 2.0113 | 0.609 | 0.0349 |
| 2021_pnw_heat_dome | v1 | 189 | 92 | 2.2812 | 0.9499 | 0.815 | 0.0207 |
| 2022_tx_heat | v1.5 | 616 | 214 | 0.4255 | 1.1836 | 0.771 | 0.0368 |
| 2022_tx_heat | v1 | 189 | 214 | 2.2812 | 2.0006 | 0.607 | 0.0260 |
| 2023_full_year | v1.5 | 830 | 365 | 0.5316 | 1.0616 | 0.827 | 0.0422 |
| 2023_full_year | v1 | 189 | 365 | 2.2812 | 1.7389 | 0.666 | 0.0227 |
| 2024_full_year | v1.5 | 1195 | 366 | 0.7916 | 1.0900 | 0.880 | 0.0375 |
| 2024_full_year | v1 | 189 | 366 | 2.2812 | 2.0423 | 0.585 | 0.0191 |
| 2025_full_year | v1.5 | 1561 | 365 | 0.7208 | 1.0304 | 0.899 | 0.0314 |
| 2025_full_year | v1 | 189 | 365 | 2.2812 | 1.9707 | 0.608 | 0.0230 |

**Peg recurrence:** minimum in-fold v1.5 `KMIA/max` var_intercept across all folds = 0.4255. (Floor is 0.01; pegged ⇔ within 1% of 0.01.) → peg does NOT recur in-fold. On hold-out CRPS, v1.5 beats frozen v1 on **4/5** folds; on 90% coverage closer-to-nominal, v1.5 wins **4/5** folds. → **Measurable degradation** possible — see CRPS / coverage above before promotion.

## KPHL (v1.5-only — no v1 reference)
| Fold | target | n_train | n_test | CRPS | Brier | cov_50 | cov_80 | cov_90 | low_decile_mean_p |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2021_pnw_heat_dome | max | 100 | 92 | 2.8289 | 0.03126 | 0.185 | 0.402 | 0.478 | 0.0172 |
| 2021_pnw_heat_dome | min | 100 | 92 | 4.0510 | 0.00365 | 0.022 | 0.022 | 0.022 | 0.0000 |
| 2022_tx_heat | max | 616 | 214 | 1.8283 | 0.07685 | 0.458 | 0.752 | 0.864 | 0.0386 |
| 2022_tx_heat | min | 616 | 214 | 1.7824 | 0.06241 | 0.364 | 0.654 | 0.799 | 0.0508 |
| 2023_full_year | max | 830 | 365 | 1.9085 | 0.08828 | 0.537 | 0.844 | 0.923 | 0.0418 |
| 2023_full_year | min | 830 | 365 | 1.5059 | 0.08123 | 0.501 | 0.795 | 0.907 | 0.0535 |
| 2024_full_year | max | 1195 | 366 | 1.9046 | 0.08978 | 0.552 | 0.803 | 0.913 | 0.0475 |
| 2024_full_year | min | 1195 | 366 | 1.5770 | 0.08257 | 0.486 | 0.781 | 0.902 | 0.0528 |
| 2025_full_year | max | 1561 | 365 | 2.0416 | 0.08119 | 0.490 | 0.803 | 0.893 | 0.0378 |
| 2025_full_year | min | 1561 | 365 | 1.4714 | 0.08180 | 0.493 | 0.844 | 0.915 | 0.0500 |

## Aggregate verdict
Across all 5 folds × 6 metric families (CRPS, Brier-overall, Cov-50, Cov-80, Cov-90, Low-decile-0.0-0.1), v1.5 wins **21**, v1 wins **9**, ties **0**.

**Verdict: v1.5 dominates**

## Caveats
* The 2021 PNW heat-dome fold gives v1.5 only ~100 training days (the GEFSv12 5y window starts 2020-09-23). v1.5 CRPS suffers there because seasonal harmonics + intercept + slope cannot be reliably estimated from <1 yr; that fold should be read as a sample-size pathology, not a regime failure.
* The v1 artifacts were trained on Open-Meteo multi-model previous-day-1 ensembles (`gfs_seamless`, `ecmwf_ifs025`, `icon_seamless`) whose mean/std distributions differ from GEFSv12 raw. Applying v1 params to GEFSv12 inputs is a deliberate stress test; v1's poor CRPS on test reflects domain mismatch, not v1 calibration failure on its training domain.
* `predict_seasonal` is shared by both specs; no v1 source files or v1 artifacts were modified by Stage 5.

## Artifact paths
* Local results: `/home/user/workspace/kb4_5yr_ingestion/artifacts/stage5_walkforward/results.parquet`
* S3 results:    `s3://kalshibot4-staging/artifacts/stage5_walkforward/results.parquet`
* Harness:       `scripts/backtest/stage5/stage5_walkforward.py`
* Report:        `/home/user/workspace/kb4_5yr_ingestion/STAGE5_WALKFORWARD_REPORT.md`
