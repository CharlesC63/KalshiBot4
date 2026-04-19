"""Regenerate the tiny synthetic GOES-like NetCDF fixture.

Run: ``python tests/backtest/fixtures/goes/make_fixture.py``

Produces ``tiny_acmc.nc`` — a 5x5 lat/lon grid centered on KLAX with a
binary cloud mask ``BCM`` (0=clear, 1=cloudy). The fixture is intentionally
tiny (~a few KB) so it can be committed to the repo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

HERE = Path(__file__).parent


def build() -> xr.Dataset:
    # 5x5 grid centered on KLAX (33.94 N, -118.41 W), ~0.1 deg spacing.
    lats = np.linspace(33.84, 34.04, 5, dtype="float32")
    lons = np.linspace(-118.51, -118.31, 5, dtype="float32")
    # 3/25 = 0.12 cloudy fraction (below 0.3 threshold → "clear").
    bcm = np.zeros((5, 5), dtype="uint8")
    bcm[0, 0] = 1
    bcm[0, 1] = 1
    bcm[1, 0] = 1
    ds = xr.Dataset(
        data_vars={
            "BCM": (("lat", "lon"), bcm, {"long_name": "Binary Cloud Mask", "units": "1"}),
        },
        coords={
            "lat": ("lat", lats, {"units": "degrees_north"}),
            "lon": ("lon", lons, {"units": "degrees_east"}),
        },
        attrs={
            "title": "Synthetic GOES-16 ABI-L2 ACMC tiny fixture",
            "platform_ID": "G16",
            "time_coverage_start": "2023-06-15T10:00:00Z",
            "time_coverage_end": "2023-06-15T10:00:30Z",
        },
    )
    return ds


if __name__ == "__main__":
    ds = build()
    out = HERE / "tiny_acmc.nc"
    ds.to_netcdf(out, engine="netcdf4")
    print(f"Wrote {out} ({out.stat().st_size} bytes)")
