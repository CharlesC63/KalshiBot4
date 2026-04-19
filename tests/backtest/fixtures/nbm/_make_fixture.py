"""Regenerate the tiny NBM fixture (pickled xarray.Dataset).

Run from the repo root:

    python tests/backtest/fixtures/nbm/_make_fixture.py
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import xarray as xr


def main() -> None:
    lat1d = np.linspace(25.0, 48.0, 10)
    lon1d = np.linspace(-125.0, -70.0, 12)
    lon2d, lat2d = np.meshgrid(lon1d, lat1d)
    t2m = 273.15 + (30.0 - 0.5 * (lat2d - 25.0)) + 0.1 * (lon2d + 100.0)
    t2m = t2m.astype(np.float32)
    ds = xr.Dataset(
        data_vars={"t2m": (("y", "x"), t2m)},
        coords={
            "latitude": (("y", "x"), lat2d),
            "longitude": (("y", "x"), lon2d),
        },
        attrs={"synthetic": "tiny NBM fixture for KB4 backtest tests"},
    )
    out = Path(__file__).parent / "tiny_nbm.pkl"
    with out.open("wb") as fh:
        pickle.dump(ds, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
