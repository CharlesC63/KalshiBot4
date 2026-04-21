"""Compare 2yr backtest runs: compute mean/median CRPS overall + per-station + overlap-5."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

RESULTS = Path("/home/user/workspace/kb4/data/backtest/results")
OVERLAP_5 = {"KNYC", "KMDW", "KMIA", "KLAX", "KDEN"}

RUNS = {
    "v0.3 tw=90 (Stage1/Seasonal)":      RESULTS / "stage1_full_2yr_v3_tw90"    / "predictions.parquet",
    "v0.3 tw=180 (Stage1/Seasonal)":     RESULTS / "stage1_full_2yr_v3_tw180"   / "predictions.parquet",
    "v0.5b tw=180 (Stage2/Micro)":       RESULTS / "stage2_full_2yr_v5b_tw180"  / "predictions.parquet",
    "v0.6 tw=180 (Stage4/EMOS-GB)":      RESULTS / "stage4_full_2yr_v6_tw180"   / "predictions.parquet",
    "v0.7 tw=365 (Stage4/EMOS-GB)":      RESULTS / "stage4_full_2yr_v7_tw365"   / "predictions.parquet",
}

def _crps_col(df: pd.DataFrame) -> pd.Series:
    for c in ("crps", "CRPS", "crps_calibrated", "crps_cal"):
        if c in df.columns:
            return df[c]
    raise RuntimeError(f"no CRPS col in {list(df.columns)}")

def summarize(name: str, path: Path) -> dict | None:
    if not path.exists():
        print(f"[skip] {name} -> {path} missing")
        return None
    df = pd.read_parquet(path)
    crps = _crps_col(df).dropna()
    station_col = "station" if "station" in df.columns else ("Station" if "Station" in df.columns else None)
    n = len(crps)
    mean_all = float(crps.mean())
    median_all = float(crps.median())
    out = {
        "run": name,
        "rows": n,
        "mean_full": mean_all,
        "median_full": median_all,
    }
    if station_col:
        df2 = df[df[_crps_col(df).name].notna()].copy()
        df2["_crps"] = _crps_col(df2)
        overlap_mask = df2[station_col].isin(OVERLAP_5)
        if overlap_mask.any():
            out["mean_overlap5"] = float(df2.loc[overlap_mask, "_crps"].mean())
            out["median_overlap5"] = float(df2.loc[overlap_mask, "_crps"].median())
            out["overlap5_rows"] = int(overlap_mask.sum())
        out["per_station"] = (
            df2.groupby(station_col)["_crps"].mean().round(4).to_dict()
        )
    return out

def main() -> int:
    results = []
    for name, path in RUNS.items():
        r = summarize(name, path)
        if r:
            results.append(r)
    if not results:
        print("no results found")
        return 1

    # Print summary table
    print("\n" + "=" * 100)
    print(f"{'Run':<38} {'N':>6} {'Mean Full':>10} {'Med Full':>10} {'Mean O5':>10} {'Med O5':>10}")
    print("-" * 100)
    for r in results:
        n = r["rows"]
        mf = r["mean_full"]
        medf = r["median_full"]
        mo = r.get("mean_overlap5", float("nan"))
        medo = r.get("median_overlap5", float("nan"))
        print(f"{r['run']:<38} {n:>6} {mf:>10.4f} {medf:>10.4f} {mo:>10.4f} {medo:>10.4f}")
    print("=" * 100)

    # Per-station for champion candidate (lowest mean_full)
    champion = min(results, key=lambda r: r["mean_full"])
    print(f"\nLowest Mean Full CRPS: {champion['run']} = {champion['mean_full']:.4f}")
    if "per_station" in champion:
        print("\nPer-station breakdown for lowest-CRPS run:")
        for s, v in sorted(champion["per_station"].items()):
            tag = " *" if s in OVERLAP_5 else ""
            print(f"  {s}{tag}: {v:.4f}")

    # Save json
    out = Path("/home/user/workspace/kb4/data/backtest/results/_2yr_comparison_summary.json")
    import json
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nWrote {out}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
