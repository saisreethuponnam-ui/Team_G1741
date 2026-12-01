"""
Stage 2A: read-only pipeline diagnostics for AeroSense AI.

Tests, with evidence, the questions raised by the Stage 1 audit:
  B. Are the PM2.5 lag/rolling features in feature_engineered.csv exactly
     reproducible from the raw combined file? (replication test)
  C. Where did the 59,785 removed rows go, and why do ~1,806 rows have no
     row at t-1h?
  D. Is the 98.54% rolling-mean match an artefact of how the Stage 1 audit
     rebuilt the series? (mismatch vs. position inside a contiguous run)
  E. How exposed are the inputs to unlimited forward-fill? What values does
     wind direction take?
Writes nothing.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "dataset" / "processed" / "combined_air_quality.csv"
FEAT = ROOT / "dataset" / "processed" / "feature_engineered.csv"

PM = "PM2.5"
LAGS = [1, 3, 6, 24]
WINDOWS = [3, 6, 24]
FEAT_COLS = [f"{PM}_lag_{k}" for k in LAGS] + [f"{PM}_rolling_{w}" for w in WINDOWS]
INPUT_COLS = ["PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]

pd.set_option("display.width", 200)


def run_lengths(mask):
    """Lengths of consecutive True runs in a boolean array."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return np.array([], dtype=int)
    d = np.diff(np.r_[False, m, False].astype(int))
    return np.where(d == -1)[0] - np.where(d == 1)[0]


raw = pd.read_csv(RAW)
raw["timestamp"] = pd.to_datetime(raw[["year", "month", "day", "hour"]])
raw = raw.sort_values(["station", "timestamp"]).reset_index(drop=True)
stored = pd.read_csv(FEAT, usecols=["station", "timestamp", PM] + FEAT_COLS,
                     parse_dates=["timestamp"])
print(f"Raw combined file : {raw.shape[0]:,} rows")
print(f"Feature file      : {stored.shape[0]:,} rows")

# ---------------------------------------------------------------- A
print("\n=== A. RAW COMPLETENESS (per station) ===")
rows = []
for st, g in raw.groupby("station"):
    full = pd.date_range(g["timestamp"].min(), g["timestamp"].max(), freq="h")
    runs = run_lengths(g[PM].isna())
    rows.append({
        "station": st, "rows": len(g), "expected_rows": len(full),
        "missing_timestamps": len(full) - g["timestamp"].nunique(),
        "pm25_missing": int(g[PM].isna().sum()),
        "pm25_gap_runs": len(runs),
        "longest_gap_h": int(runs.max()) if len(runs) else 0,
    })
a = pd.DataFrame(rows)
print(a.to_string(index=False))
print(f"TOTAL missing timestamps: {a['missing_timestamps'].sum()}  "
      f"(0 means row-based windows == time-based windows)")
print(f"TOTAL missing PM2.5 readings: {a['pm25_missing'].sum():,} in {a['pm25_gap_runs'].sum():,} gap runs")

# ---------------------------------------------------------------- B
print("\n=== B. REPLICATION: rebuild PM2.5 features from raw, compare to stored ===")
by = raw.groupby("station")
rep = raw[["station", "timestamp", PM]].copy()
for k in LAGS:
    prev_t = by["timestamp"].shift(k)
    ok = (raw["timestamp"] - prev_t) == pd.Timedelta(hours=k)
    rep[f"{PM}_lag_{k}"] = by[PM].shift(k).where(ok)
for w in WINDOWS:
    rep[f"{PM}_rolling_{w}"] = by[PM].transform(
        lambda x, w=w: x.shift(1).rolling(w, min_periods=w).mean())

cmp = stored.merge(rep, on=["station", "timestamp"], suffixes=("_stored", "_rep"), how="left")
print(f"Stored rows matched to a raw row: {cmp[PM + '_rep'].notna().sum():,} of {len(stored):,}")
for c in [PM] + FEAT_COLS:
    d = (cmp[c + "_stored"] - cmp[c + "_rep"]).abs()
    print(f"{c:<18} exact-match rate {(d < 1e-6).mean():8.4%}   max abs diff {d.max():.2e}")
print("-> 100% everywhere = stored features are exactly what the code intends.")
print("   Anything below 100% is a REAL discrepancy: send it to me.")

# ---------------------------------------------------------------- C
print("\n=== C. WHERE DID THE REMOVED ROWS GO? ===")
survive = rep[[PM] + FEAT_COLS].notna().all(axis=1)
n_raw = len(raw)
n_tgt = int(raw[PM].isna().sum())
n_hist = int((~survive).sum()) - n_tgt
n_other = int(survive.sum()) - len(stored)
print(f"Raw rows                                        : {n_raw:,}")
print(f"  removed: PM2.5 target itself missing          : {n_tgt:,}")
print(f"  removed: PM2.5 present, history window broken : {n_hist:,}  (the 24h 'shadow')")
print(f"  removed: other columns NaN (not PM2.5-based)  : {n_other:,}")
print(f"Final rows                                      : {len(stored):,}")

rep = rep.merge(stored[["station", "timestamp"]], on=["station", "timestamp"],
                how="left", indicator="src")
rep["in_final"] = rep["src"].eq("both")
by_rep = rep.groupby("station")
prev_in_final = by_rep["in_final"].shift(1, fill_value=False)
sel = rep["in_final"] & ~prev_in_final
prev_vals = by_rep[[PM] + FEAT_COLS].shift(1)[sel]
hist_nan = prev_vals[FEAT_COLS].isna().any(axis=1)
print(f"\nFinal rows whose t-1h row is absent: {int(sel.sum()):,}  (Stage 1 audit said 1,806)")
print(f"  t-1 row's own PM2.5 missing (should be 0)           : {int(prev_vals[PM].isna().sum())}")
print(f"  t-1 row dropped because its PM2.5 history had a gap : {int((hist_nan & prev_vals[PM].notna()).sum())}")
print(f"  t-1 row had complete PM2.5 features (other reason)  : {int((~hist_nan & prev_vals[PM].notna()).sum())}")

# ---------------------------------------------------------------- D
print("\n=== D. IS THE 98.54% AN ARTEFACT OF THE STAGE 1 AUDIT? ===")
sd = stored.sort_values(["station", "timestamp"]).reset_index(drop=True)
new_run = sd.groupby("station")["timestamp"].diff() != pd.Timedelta(hours=1)
sd["run_id"] = new_run.cumsum()
sd["pos_in_run"] = sd.groupby("run_id").cumcount()
sd["audit_roll3"] = np.nan
for stn, g in sd.groupby("station"):
    s = g.set_index("timestamp")[PM]
    full = pd.date_range(s.index.min(), s.index.max(), freq="h")
    est = s.reindex(full).shift(1).rolling(3, min_periods=1).mean().reindex(s.index)
    sd.loc[g.index, "audit_roll3"] = est.to_numpy()
sd["mismatch"] = ~((sd[f"{PM}_rolling_3"] - sd["audit_roll3"]).abs() < 1e-3)

n_runs = sd["run_id"].nunique()
print(f"Contiguous hourly runs in the final data: {n_runs:,}")
print(f"Audit-style mismatch rate: {sd['mismatch'].mean():.2%}   "
      f"(predicted if H1 holds: about 3 x runs / rows = {3 * n_runs / len(sd):.2%})")
tab = sd.groupby(sd["pos_in_run"].clip(upper=3))["mismatch"].agg(
    rows="size", mismatches="sum", rate="mean")
tab["rate"] = (tab["rate"] * 100).round(2)
tab.index = ["pos 0", "pos 1", "pos 2", "pos 3+"]
print(tab.to_string())
print("-> H1 confirmed if the mismatches sit at pos 0-2 and the rate at pos 3+ is ~0%.")
same3 = (sd[PM] == sd[f"{PM}_lag_3"]).mean()
print(f"Share of rows where PM2.5(t) == PM2.5(t-3): {same3:.2%}  "
      f"(explains the 3.43% 'leak' match if close to it)")

# ---------------------------------------------------------------- E
print("\n=== E. FORWARD-FILL EXPOSURE (feature_engineering.py ffill has no limit) ===")
rows = []
for c in INPUT_COLS:
    r = np.concatenate([run_lengths(g[c].isna()) for _, g in raw.groupby("station")])
    rows.append({"column": c, "pct_missing": round(100 * raw[c].isna().mean(), 2),
                 "gap_runs": len(r), "runs_over_6h": int((r > 6).sum()),
                 "runs_over_24h": int((r > 24).sum()),
                 "longest_h": int(r.max()) if len(r) else 0})
print(pd.DataFrame(rows).to_string(index=False))
print("\nWind direction values (raw 'wd'):")
print(raw["wd"].value_counts(dropna=False).to_string())