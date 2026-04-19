"""Regenerate the tiny ERA5 netCDF fixture used by offline tests.

Produces a 1-station bounding box (3x3 grid, 0.25° spacing) centred on
KNYC with 48 hourly samples starting 2024-01-01 00:00 UTC. Temperature is
a deterministic sinusoid plus a grid bias so we can verify nearest-neighbour
selection. Total size is ~6 KB uncompressed.

Run manually to refresh::

    python tests/backtest/fixtures/era5/_make_fixture.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).parent
OUT = HERE / "tiny.nc"


def build() -> xr.Dataset:
    # 3 lats, 3 lons around KNYC (40.7789, -73.9692).
    lats = np.array([41.00, 40.75, 40.50], dtype="float32")  # ERA5 is N→S.
    lons = np.array([-74.25, -74.00, -73.75], dtype="float32")
    # 48 hourly samples starting at 2024-01-01 00:00 UTC.
    # Use naive datetimes (netCDF CF convention assumes UTC via units).
    times = pd.date_range("2024-01-01T00:00:00", periods=48, freq="1h")

    # Diurnal sinusoid: mean 275 K (~35 °F), amplitude 5 K.
    hours = np.arange(48)
    base = 275.0 + 5.0 * np.sin(2 * np.pi * (hours - 6) / 24.0)
    # Per-grid-cell bias so nearest-neighbour selection can be detected.
    # Centre cell (index [1,1]) gets 0 bias.
    bias = np.array(
        [
            [0.10, 0.05, 0.10],
            [0.05, 0.00, 0.05],
            [0.10, 0.05, 0.10],
        ],
        dtype="float32",
    )
    # Shape: (time, lat, lon).
    data = (base[:, None, None] + bias[None, :, :]).astype("float32")

    ds = xr.Dataset(
        data_vars={"t2m": (("time", "latitude", "longitude"), data)},
        coords={
            "time": times,
            "latitude": lats,
            "longitude": lons,
        },
        attrs={
            "title": "KB4 ERA5 tiny offline fixture (KNYC, 2024-01-01..02)",
            "source": "Synthetic — not real ERA5",
        },
    )
    ds["t2m"].attrs["units"] = "K"
    ds["t2m"].attrs["long_name"] = "2 metre temperature"
    return ds


def main() -> None:
    ds = build()
    # Encoding: compact float32, no _FillValue.
    encoding = {"t2m": {"dtype": "float32", "zlib": True, "complevel": 4}}
    ds.to_netcdf(OUT, encoding=encoding)
    size = OUT.stat().st_size
    print(f"Wrote {OUT} ({size} bytes)")


if __name__ == "__main__":
    main()
