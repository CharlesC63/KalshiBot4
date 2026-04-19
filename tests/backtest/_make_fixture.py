"""Helper script to generate the tiny backtest fixture parquet.

Creates a synthetic dataset with 5 stations × 90 days × 2 targets.
Run once as part of the build:

    python tests/backtest/_make_fixture.py

The output is checked in at tests/backtest/fixtures/tiny_backtest.parquet.
"""

from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np
import pandas as pd

STATIONS = ["KNYC", "KMDW", "KMIA", "KLAX", "KDEN"]
N_DAYS = 90
TARGETS = ["max", "min"]
START_DATE = datetime.date(2023, 6, 1)
SEED = 42


def make_fixture() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []

    for station in STATIONS:
        # Station-specific temperature profile.
        base_max = {"KNYC": 80.0, "KMDW": 78.0, "KMIA": 88.0, "KLAX": 75.0, "KDEN": 82.0}[
            station
        ]
        base_min = base_max - 15.0

        for day_i in range(N_DAYS):
            date = START_DATE + datetime.timedelta(days=day_i)
            doy = date.timetuple().tm_yday

            for target in TARGETS:
                base_temp = base_max if target == "max" else base_min
                # Seasonal + noise.
                seasonal = 5.0 * np.sin(2 * np.pi * doy / 365)
                true_temp = base_temp + seasonal + rng.normal(0, 3.0)
                ens_mean = true_temp + rng.normal(0.5, 1.0)
                ens_std = max(1.5, rng.normal(2.5, 0.5))

                rows.append({
                    "station": station,
                    "date": str(date),
                    "target": target,
                    "ensemble_mean": float(ens_mean),
                    "ensemble_std": float(ens_std),
                    "obs": float(true_temp),
                    "doy": int(doy),
                    # Minimal orderbook cols (empty).
                    "yes_ask": 55,
                    "yes_bid": 45,
                    "mid": 50.0,
                })

    return pd.DataFrame(rows)


def main() -> None:
    output = Path(__file__).parent / "fixtures" / "tiny_backtest.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    df = make_fixture()
    df.to_parquet(output, index=False)
    print(f"Wrote {len(df)} rows to {output}")


if __name__ == "__main__":
    main()
