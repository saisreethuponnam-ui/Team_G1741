"""
Stage 5: verify the shared feature builder and print the validation-fold design.
Read-only: writes nothing. Uses validation folds inside the training period only;
no model is trained and the test period is not scored.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from aerosense import features as F

RAW = ROOT / "dataset" / "processed" / "combined_air_quality.csv"
OLD = ROOT / "dataset" / "processed" / "feature_engineered.csv"
pd.set_option("display.width", 220)

# old column -> new column (horizon 1)
MAP = {
    "PM2.5": "y",
    "PM2.5_lag_1": "pm25_lag0", "PM2.5_lag_3": "pm25_lag2",
    "PM2.5_lag_6": "pm25_lag5", "PM2.5_lag_24": "pm25_lag23",
    "PM10_lag_1": "pm10", "CO_lag_1": "co", "NO2_lag_1": "no2",
    "SO2_lag_1": "so2", "O3_lag_1": "o3",
    "TEMP_lag_1": "temp", "PRES_lag_1": "pres", "DEWP_lag_1": "dewp",
    "RAIN_lag_1": "rain", "WSPM_lag_1": "wspm",
    "PM2.5_rolling_3": "pm25_roll3", "PM2.5_rolling_6": "pm25_roll6",
    "PM2.5_rolling_24": "pm25_roll24",
    "hour_sin": "hour_sin", "hour_cos": "hour_cos",
    "month_sin": "month_sin", "month_cos": "month_cos",
}

raw = F.load_raw(RAW)
feat = F.build_features(raw, fill_limit=None)
frames = {h: F.horizon_frame(feat, h) for h in F.HORIZONS}
h1 = frames[1]

# ------------------------------------------------ 1. replication of the old dataset
print("=== 1. REPLICATION: new builder at horizon 1 vs feature_engineered.csv ===")
old = pd.read_csv(OLD, parse_dates=["timestamp"])
o = old[["station", "timestamp"] + list(MAP)].rename(columns={k: "old_" + k for k in MAP})
n = h1[["station", "target_time"] + list(MAP.values())].rename(
    columns={v: "new_" + v for v in MAP.values()})
m = o.merge(n, left_on=["station", "timestamp"], right_on=["station", "target_time"],
            how="outer", indicator=True)
print(f"Old rows: {len(old):,} | new rows: {len(h1):,}")
print(m["_merge"].value_counts().to_string())
both = m[m["_merge"] == "both"]
worst = 0.0
for k, v in MAP.items():
    d = (both["old_" + k] - both["new_" + v]).abs()
    worst = max(worst, float(d.max()))
    print(f"{k:<18} -> {v:<12} exact-match {(d < 1e-6).mean():8.4%}   max abs diff {d.max():.2e}")
print("-> Want: identical row sets (left_only = right_only = 0) and 100% everywhere.")

cutoff = F.test_cutoff(h1)
print(f"\nTest cutoff from the new frame: {cutoff}  (train_model.py used 2016-05-11 13:00:00)")

# ------------------------------------------------ 2. horizon datasets
print("\n=== 2. ROWS PER HORIZON (eligible origins with an observed target) ===")
for h, d in frames.items():
    tr = (d["target_time"] < cutoff).sum()
    print(f"h={h:>2}: {len(d):>8,} rows ({len(d) / len(h1):.1%} of h=1) | "
          f"target before cutoff {tr:>8,} | target at/after cutoff {len(d) - tr:>7,}")

# ------------------------------------------------ 3. folds + persistence reference
print("\n=== 3. ROLLING-ORIGIN VALIDATION FOLDS (training period only) ===")
folds = F.validation_folds(cutoff)
rows = []
for i, (vs, ve) in enumerate(folds, 1):
    for h, d in frames.items():
        tr, va = F.split_fold(d, vs, ve)
        assert tr["target_time"].max() < vs, "training label at/after validation start"
        assert set(tr["target_time"]).isdisjoint(set(va["target_time"])), "timestamp on both sides"
        err = va["y"] - va["pm25_lag0"]
        rows.append({"fold": i, "val_start": vs.date(), "val_end": ve.date(), "h": h,
                     "n_train": len(tr), "n_val": len(va), "stations": va["station"].nunique(),
                     "mean_PM25": va["y"].mean(), "MAE_persist": err.abs().mean(),
                     "RMSE_persist": np.sqrt((err ** 2).mean())})
print(pd.DataFrame(rows).round(2).to_string(index=False))
print("-> Persistence = last observed PM2.5. These are the references every model must beat "
      "on the same rows.\n   All assertions passed if no error appeared above.")

# ------------------------------------------------ 4. stale-input exposure in training rows
print("\n=== 4. STALE-INPUT EXPOSURE, horizon 1, TRAINING period only ===")
tr1 = h1[h1["target_time"] < cutoff]
age = tr1[[f"age_{c.lower()}" for c in F.POLL]]
print(f"Rows with any pollutant stale >6 h : {(age.max(axis=1) > 6).mean():.2%}")
print(f"Rows with any pollutant stale >24 h: {(age.max(axis=1) > 24).mean():.2%}")
print("\n% of training rows that become NaN under a limited fill:")
res = {}
for lim in (6, 24):
    fl = F.horizon_frame(F.build_features(raw, fill_limit=lim), 1)
    fl = fl[fl["target_time"] < cutoff]
    res[f"limit={lim}h"] = {c.lower(): 100 * fl[c.lower()].isna().mean() for c in F.POLL}
print(pd.DataFrame(res).round(2).to_string())
print("\nNothing was written to disk.")