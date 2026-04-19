# NBM test fixtures

`tiny_nbm.pkl` is a **pickled `xarray.Dataset`** (not a real grib2) with the
same coord/variable layout the production NBM loader produces via
`cfgrib` — a 2D `latitude`/`longitude` grid and a `t2m` 2m temperature field
in Kelvin. It spans a tiny 10×12 CONUS-ish footprint so nearest-gridpoint
lookups for the KB4 stations are exercised end-to-end.

**Why pickled `xarray.Dataset` instead of a real grib2?** Generating a valid
GRIB2 file with the NWS-standard Lambert projection and the correct WMO
metadata is non-trivial, and the shipped `eccodes` bindings are not designed
for ground-up authoring. The pickled dataset mirrors the exact output of
`xarray.open_dataset(..., engine="cfgrib", filter_by_keys={...})` with only
the 2m temperature message retained, so the downstream `extract_station_rows`
code path is exercised identically.

Regeneration:
```bash
python tests/backtest/fixtures/nbm/_make_fixture.py
```
