"""
Stage 4 (read-only): why did the saved model predict ~100-134 ug/m3 at Dingling
on 2016-07-12/13 when PM2.5 was 3-14 and PM2.5_lag_1 was 3?

Hypotheses (tested descriptively on the test period; nothing is tuned here):
  H-A  a frozen/stale pollutant input pushed the Random Forest into a wrong leaf
  H-B  older PM2.5 history (lag_6/24, rolling_6/24) pulled the prediction back
       toward the earlier heavy-pollution regime
  H-C  neither -> something else; send the output back
Method: counterfactual substitution. Re-predict the same rows after neutralising one
feature group at a time and watch how far the prediction moves.
A counterfactual shows what the MODEL is sensitive to, not what is true about the
atmosphere or the sensor.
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
WEATHER = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
OLDER_HISTORY = ["PM2.5_lag_6", "PM2.5_lag_24", "PM2.5_rolling_6", "PM2.5_rolling_24"]
STATION = "Dingling"
PROBE_TIME = pd.Timestamp("2016-07-12 16:00")
SETS = {
    "A: 12-13 Jul 2016 (large failure)": ("2016-07-12 00:00", "2016-07-13 23:00"),
    "B: 1 Jul 12:00 - 2 Jul 23:00 2016 (smaller failure)": ("2016-07-01 12:00", "2016-07-02 23:00"),
}
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 50)

# ------------------------------------------------ test set + predictions (same split)
df = pd.read_csv(FEAT, parse_dates=["timestamp"])
df = df.sort_values(["timestamp", "station"]).reset_index(drop=True)
uniq = np.sort(df["timestamp"].unique())
cutoff = uniq[int(len(uniq) * 0.80)]
train = df[df["timestamp"] < cutoff]
test = df[df["timestamp"] >= cutoff].copy()
features = joblib.load(ROOT / "models" / "feature_names.pkl")
model = joblib.load(ROOT / "models" / "best_model.pkl")
num_features = [f for f in features if f != "station"]
test["pred"] = model.predict(test[features])
test["ae_m"] = (test[TARGET] - test["pred"]).abs()
test["ae_p"] = (test[TARGET] - test[LAG1]).abs()
test["month"] = test["timestamp"].dt.to_period("M").astype(str)
print(f"Cutoff {pd.Timestamp(cutoff)} | test rows {len(test):,}")

# ------------------------------------------------ staleness (same definition as Stage 3)
raw = pd.read_csv(RAW)
raw["timestamp"] = pd.to_datetime(raw[["year", "month", "day", "hour"]])
raw = raw.sort_values(["station", "timestamp"]).reset_index(drop=True)
for c in POLL:
    last_seen = raw["timestamp"].where(raw[c].notna()).groupby(raw["station"]).ffill()
    age = (raw["timestamp"] - last_seen).dt.total_seconds() / 3600
    raw[f"age_{c}"] = age.groupby(raw["station"]).shift(1)
raw["age_max"] = raw[[f"age_{c}" for c in POLL]].max(axis=1)
test = test.merge(raw[["station", "timestamp", "age_max"]], on=["station", "timestamp"], how="left")


def skill_line(name, s):
    if len(s) == 0:
        print(f"{name:<44} n=0")
        return
    mp, mm = s["ae_p"].mean(), s["ae_m"].mean()
    print(f"{name:<44} n={len(s):>4}  MAE_persist={mp:6.2f}  MAE_model={mm:6.2f}  "
          f"skill={100 * (1 - mm / mp):+7.1f}%")


# ------------------------------------------------ 1. staleness by itself
print("\n=== 1. IS STALENESS BY ITSELF HARMFUL? (rows where some pollutant input is stale > 24 h) ===")
stale = test[test["age_max"] > 24]
in_focus = (stale["station"] == STATION) & (stale["month"] == "2016-07")
bad_days = stale["timestamp"].between("2016-07-12 00:00", "2016-07-13 23:59")
skill_line("all stale>24h rows", stale)
skill_line("  Dingling, 12-13 Jul", stale[in_focus & bad_days])
skill_line("  Dingling July, all other days", stale[in_focus & ~bad_days])
skill_line("  every other station/month", stale[~in_focus])
print("\nStale>24h rows OUTSIDE Dingling July, by station and month (top 10):")
print(stale[~in_focus].groupby(["station", "month"]).size()
      .sort_values(ascending=False).head(10).to_string())

# ------------------------------------------------ 2. which pollutant was stale?
print(f"\n=== 2. RAW OBSERVATIONS AROUND {PROBE_TIME} AT {STATION} (what was really measured?) ===")
g = raw[raw["station"] == STATION].set_index("timestamp")
rows = []
for c in POLL:
    before = g.loc[:PROBE_TIME - pd.Timedelta(hours=1), c].dropna()
    after = g.loc[PROBE_TIME:, c].dropna()
    rows.append({
        "pollutant": c,
        "last_real_obs": before.index.max(),
        "last_real_value": before.iloc[-1],
        "next_real_obs": after.index.min() if len(after) else pd.NaT,
        "next_real_value": after.iloc[0] if len(after) else np.nan,
    })
print(pd.DataFrame(rows).to_string(index=False))
print("-> A long gap between last_real_obs and the probe time marks the stale input. "
      "The model saw the last real value repeated.")

# ------------------------------------------------ 3. how unusual were the inputs?
print(f"\n=== 3. MODEL INPUTS AT {PROBE_TIME}, AS PERCENTILE OF {STATION}'S TRAINING DATA ===")
tr = train[train["station"] == STATION]
probe = test[(test["station"] == STATION) & (test["timestamp"] == PROBE_TIME)]
if probe.empty:
    print("Probe row not in the test set; skipping.")
else:
    row = probe.iloc[0]
    out = [{"feature": f, "value": round(float(row[f]), 2),
            "percentile_in_train": round(100 * float((tr[f] <= row[f]).mean()), 1)}
           for f in num_features]
    print(pd.DataFrame(out).to_string(index=False))
    print(f"actual = {row[TARGET]}, persistence = {row[LAG1]}, model = {row['pred']:.1f}")
    print("-> Percentiles near 0 or 100 mean an unusual input. Several such inputs together "
          "may be rare in training.")

# ------------------------------------------------ 4. counterfactuals
print("\n=== 4. COUNTERFACTUALS: neutralise one feature group, re-predict the same rows ===")
med = tr[num_features].median()
poll_all = {f"{c}_lag_1": med[f"{c}_lag_1"] for c in POLL}
flat = {c: "lag1" for c in OLDER_HISTORY}      # "lag1" = set equal to PM2.5_lag_1
scenarios = {"(base) as recorded": {}}
for c in POLL:
    scenarios[f"{c}_lag_1 -> train median"] = {f"{c}_lag_1": med[f"{c}_lag_1"]}
scenarios["all 5 pollutant lags -> median"] = poll_all
scenarios["weather lags -> median"] = {f"{w}_lag_1": med[f"{w}_lag_1"] for w in WEATHER}
scenarios["older PM2.5 history -> = lag_1"] = flat
scenarios["pollutants AND older history"] = {**poll_all, **flat}


def run_set(label, start, end):
    sub = test[(test["station"] == STATION) & test["timestamp"].between(start, end)]
    if sub.empty:
        print(f"\n[{label}] no rows"); return
    y = sub[TARGET].to_numpy(float)
    print(f"\n[{label}]  rows={len(sub)}  mean actual={y.mean():.1f}  "
          f"persistence MAE={sub['ae_p'].mean():.2f}")
    res, base = [], None
    for name, changes in scenarios.items():
        X = sub[features].copy()
        for col, val in changes.items():
            X[col] = sub[LAG1].to_numpy() if isinstance(val, str) else val
        p = model.predict(X)
        base = p.mean() if base is None else base
        res.append({"scenario": name, "mean_pred": p.mean(),
                    "change_vs_base": p.mean() - base,
                    "MAE_vs_actual": np.abs(y - p).mean()})
    print(pd.DataFrame(res).round(1).to_string(index=False))


for label, (s, e) in SETS.items():
    run_set(label, s, e)
print("\nNothing was written to disk.")