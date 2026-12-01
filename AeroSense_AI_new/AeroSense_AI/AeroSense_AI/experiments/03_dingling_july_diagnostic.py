"""
Stage 3 (read-only): why is the model worse than persistence at Dingling in July 2016?

Competing explanations, tested descriptively:
  (a) time-specific   : July 2016 is hard for every station          -> Table 1
  (b) station-specific: something unusual at Dingling that month      -> Tables 1-3
  (c) stale inputs    : forward-filled pollutant values mislead model -> Tables 4-5
This script only DESCRIBES the test period. It must not be used to tune anything;
any pipeline change it motivates is decided on validation folds in the training period.
Writes nothing.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "dataset" / "processed" / "combined_air_quality.csv"
FEAT = ROOT / "dataset" / "processed" / "feature_engineered.csv"

TARGET, LAG1 = "PM2.5", "PM2.5_lag_1"
POLL = ["PM10", "SO2", "NO2", "CO", "O3"]
FOCUS_STATION, FOCUS_MONTH = "Dingling", "2016-07"
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 50)

# ---------------------------------------------- test set + predictions (same split)
df = pd.read_csv(FEAT, parse_dates=["timestamp"])
df = df.sort_values(["timestamp", "station"]).reset_index(drop=True)
uniq = np.sort(df["timestamp"].unique())
cutoff = uniq[int(len(uniq) * 0.80)]
test = df[df["timestamp"] >= cutoff].copy()
features = joblib.load(ROOT / "models" / "feature_names.pkl")
model = joblib.load(ROOT / "models" / "best_model.pkl")
test["pred"] = model.predict(test[features])
test["ae_m"] = (test[TARGET] - test["pred"]).abs()
test["ae_p"] = (test[TARGET] - test[LAG1]).abs()
test["month"] = test["timestamp"].dt.to_period("M").astype(str)
print(f"Cutoff {pd.Timestamp(cutoff)} | test rows {len(test):,}")

# ---------------------------------------------- staleness of forward-filled inputs
# age_X = hours since pollutant X was last REALLY observed, as of t-1
# (t-1 is the time the *_lag_1 feature refers to). 0 means observed at t-1.
raw = pd.read_csv(RAW)
raw["timestamp"] = pd.to_datetime(raw[["year", "month", "day", "hour"]])
raw = raw.sort_values(["station", "timestamp"]).reset_index(drop=True)
for c in POLL:
    last_seen = raw["timestamp"].where(raw[c].notna())
    last_seen = last_seen.groupby(raw["station"]).ffill()
    age = (raw["timestamp"] - last_seen).dt.total_seconds() / 3600
    raw[f"age_{c}"] = age.groupby(raw["station"]).shift(1)
age_cols = [f"age_{c}" for c in POLL]
raw["age_max"] = raw[age_cols].max(axis=1)

test = test.merge(raw[["station", "timestamp"] + age_cols + ["age_max"]],
                  on=["station", "timestamp"], how="left")
test["excess"] = test["ae_m"] - test["ae_p"]   # positive = model worse than persistence

# ---------------------------------------------- Table 1: station x month
print("\n=== 1. MEAN (model MAE - persistence MAE), STATION x MONTH. Positive = model worse ===")
piv = test.pivot_table(index="station", columns="month", values="excess", aggfunc="mean")
piv.loc["ALL STATIONS"] = test.groupby("month")["excess"].mean()
print(piv.round(2).to_string())

# ---------------------------------------------- Table 2: Dingling July daily
f = test[(test["station"] == FOCUS_STATION) & (test["month"] == FOCUS_MONTH)].copy()
f["date"] = f["timestamp"].dt.date
print(f"\n=== 2. {FOCUS_STATION} {FOCUS_MONTH}: DAILY BEHAVIOUR ({len(f)} hours) ===")
daily = f.groupby("date").agg(n=("ae_m", "size"), mean_actual=(TARGET, "mean"),
                              mean_pred=("pred", "mean"), max_actual=(TARGET, "max"),
                              MAE_persist=("ae_p", "mean"), MAE_model=("ae_m", "mean"))
daily["bias(act-pred)"] = daily["mean_actual"] - daily["mean_pred"]
daily["model_minus_persist"] = daily["MAE_model"] - daily["MAE_persist"]
print(daily.round(2).to_string())
exc = f.groupby("date")["excess"].sum().sort_values(ascending=False)
print(f"\nNet excess error in the month: {exc.sum():,.0f} ug/m3 summed over {len(f)} hours")
print("Three worst days (summed excess error):")
print(exc.head(3).round(0).to_string())

# ---------------------------------------------- Table 3: worst hours
print(f"\n=== 3. {FOCUS_STATION} {FOCUS_MONTH}: 15 HOURS WHERE THE MODEL LOST MOST TO PERSISTENCE ===")
cols = ["timestamp", TARGET, LAG1, "pred", "ae_p", "ae_m", "excess",
        "PM10_lag_1", "CO_lag_1", "NO2_lag_1", "age_max"]
print(f.sort_values("excess", ascending=False).head(15)[cols].round(1).to_string(index=False))
print("age_max = hours since the stalest of PM10/SO2/NO2/CO/O3 was really observed (as of t-1).")

# ---------------------------------------------- Table 4: staleness buckets
bins = [-0.1, 0.5, 6, 24, np.inf]
labels = ["fresh (all 5 observed at t-1)", "stale 1-6 h", "stale 6-24 h", "stale >24 h"]
test["stale_bucket"] = pd.cut(test["age_max"], bins=bins, labels=labels)


def bucket_table(sub):
    t = sub.groupby("stale_bucket", observed=True).agg(
        n=("ae_m", "size"), MAE_persist=("ae_p", "mean"), MAE_model=("ae_m", "mean"))
    t["share_of_rows_%"] = 100 * t["n"] / t["n"].sum()
    t["skill_%"] = 100 * (1 - t["MAE_model"] / t["MAE_persist"])
    return t.round(2)


print("\n=== 4a. MODEL SKILL BY INPUT STALENESS, ALL TEST ROWS ===")
print(bucket_table(test).to_string())
print(f"\n=== 4b. SAME TABLE, {FOCUS_STATION} {FOCUS_MONTH} ONLY ===")
print(bucket_table(test[(test["station"] == FOCUS_STATION) & (test["month"] == FOCUS_MONTH)]).to_string())
print("Caution: stale periods may coincide with particular seasons or stations; "
      "this table is descriptive, not causal.")

# ---------------------------------------------- Table 5: which pollutants are stale
def stale_share(sub):
    return {c: 100 * (sub[f"age_{c}"] > 6).mean() for c in POLL}


print("\n=== 5. % OF HOURS WITH EACH INPUT STALE BY MORE THAN 6 HOURS ===")
comp = pd.DataFrame({
    f"{FOCUS_STATION} {FOCUS_MONTH}": stale_share(f),
    f"{FOCUS_STATION} other test months": stale_share(
        test[(test["station"] == FOCUS_STATION) & (test["month"] != FOCUS_MONTH)]),
    "All stations, all test": stale_share(test),
})
print(comp.round(1).to_string())