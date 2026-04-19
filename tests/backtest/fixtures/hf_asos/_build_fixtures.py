"""One-off helper to regenerate the tiny HF-ASOS fixture parquet files.

Run manually:
    python tests/backtest/fixtures/hf_asos/_build_fixtures.py

Produces two fixture files (KNYC, KMDW) for 2024-07-01, 5 rows each,
matching the backfill_hf_asos.OUTPUT_COLUMNS schema.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

OUT_DIR = Path(__file__).parent


def _mk_day(station: str, date: str, base_temp: float) -> pd.DataFrame:
    # 5 rows at 2-minute cadence starting 14:00 UTC.
    start = pd.Timestamp(f"{date}T14:00:00Z")
    ts = [start + pd.Timedelta(minutes=2 * i) for i in range(5)]
    df = pd.DataFrame({
        "timestamp_utc": pd.to_datetime(ts, utc=True),
        "station": [station] * 5,
        "air_temp_c": pd.Series(
            [base_temp, base_temp + 0.1, base_temp + 0.2, base_temp + 0.3, base_temp + 0.4],
            dtype="float32",
        ),
        "dewpoint_c": pd.Series(
            [base_temp - 5.0] * 5, dtype="float32"
        ),
        "wind_speed_ms": pd.Series([3.0, 3.2, 3.4, 3.1, 2.9], dtype="float32"),
        "wind_dir_deg": pd.Series([180.0, 185.0, 190.0, 182.0, 178.0], dtype="float32"),
        "altimeter_pa": pd.Series([101325.0] * 5, dtype="float32"),
        "sea_level_pressure_pa": pd.Series([101500.0] * 5, dtype="float32"),
        "precip_mm_last_5m": pd.Series([0.0] * 5, dtype="float32"),
    })
    return df


def main() -> None:
    fixtures = [
        ("KNYC", "2024-07-01", 28.0),
        ("KMDW", "2024-07-01", 26.0),
    ]
    for station, date, temp in fixtures:
        df = _mk_day(station, date, temp)
        out = OUT_DIR / f"{station}_{date}.parquet"
        df.to_parquet(out, index=False)
        print(f"wrote {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
