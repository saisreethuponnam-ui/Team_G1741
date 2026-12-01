"""
Stage 2B: evaluation reliability checks for AeroSense AI.

Uses the SAME split as train_model.py (80th percentile of unique timestamps).
  1. Is the model's edge over persistence statistically reliable?
     (block-bootstrap CI, 7-day blocks, all stations resampled together)
  2. Where does the edge come from? Ex-ante regimes (known at t-1) vs
     ex-post sudden rises/falls (outcome-defined, descriptive only).
  3. Station table, and a deep-dive on Dingling.
Writes NEW files: outputs/02b_regimes.csv, outputs/02b_station_skill.csv
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset" / "processed" / "feature_engineered.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

TARGET, LAG1, LAG3 = "PM2.5", "PM2.5_lag_1", "PM2.5_lag_3"
BLOCK_DAYS = 7
N_BOOT = 2000
rng = np.random.default_rng(42)
pd.set_option("display.width", 220)

# ------------------------------------------------------------- data + split
df = pd.read_csv(DATA)
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values(["timestamp", "station"]).reset_index(drop=True)
uniq = np.sort(df["timestamp"].unique())
cutoff = uniq[int(len(uniq) * 0.80)]
train = df[df["timestamp"] < cutoff]
test = df[df["timestamp"] >= cutoff].copy()
print(f"Cutoff {pd.Timestamp(cutoff)} | train {len(train):,} | test {len(test):,}")

features = joblib.load(ROOT / "models" / "feature_names.pkl")
model = joblib.load(ROOT / "models" / "best_model.pkl")
test["pred_model"] = model.predict(test[features])
test["err_model"] = test[TARGET] - test["pred_model"]
test["err_persist"] = test[TARGET] - test[LAG1]
test["ae_m"] = test["err_model"].abs()
test["ae_p"] = test["err_persist"].abs()
test["se_m"] = test["err_model"] ** 2
test["se_p"] = test["err_persist"] ** 2
t0 = test["timestamp"].min().normalize()
test["block"] = ((test["timestamp"].dt.normalize() - t0).dt.days // BLOCK_DAYS).astype(int)
NB = int(test["block"].max()) + 1


def skill_ci(sub):
    """MAE/RMSE skill vs persistence (1 - model/persistence) with block-bootstrap 95% CI."""
    b = sub["block"].to_numpy()
    out = {}
    for name, cm, cp, root in [("MAE", "ae_m", "ae_p", False), ("RMSE", "se_m", "se_p", True)]:
        sm = np.bincount(b, weights=sub[cm].to_numpy(), minlength=NB)
        sp = np.bincount(b, weights=sub[cp].to_numpy(), minlength=NB)
        ratio = sm.sum() / sp.sum()
        point = 1 - (np.sqrt(ratio) if root else ratio)
        idx = rng.integers(0, NB, size=(N_BOOT, NB))
        r = sm[idx].sum(axis=1) / sp[idx].sum(axis=1)
        s = 1 - (np.sqrt(r) if root else r)
        lo, hi = np.percentile(s, [2.5, 97.5])
        out.update({f"{name}_skill": point, f"{name}_lo": lo, f"{name}_hi": hi})
    return out


def regime_table(sub, col, share=True):
    total = (sub["ae_p"] - sub["ae_m"]).sum()
    rows = []
    for key, g in sub.groupby(col, observed=True):
        r = skill_ci(g)
        row = {"group": key, "n": len(g), "MAE_persist": g["ae_p"].mean(),
               "MAE_model": g["ae_m"].mean(), "skill_%": 100 * r["MAE_skill"],
               "ci_lo_%": 100 * r["MAE_lo"], "ci_hi_%": 100 * r["MAE_hi"]}
        if share:
            row["share_of_total_gain_%"] = 100 * (g["ae_p"] - g["ae_m"]).sum() / total
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------- 1. overall
print(f"\n=== 1. OVERALL SKILL VS PERSISTENCE (95% CI, {NB} blocks of {BLOCK_DAYS} days) ===")
res = skill_ci(test)
for m in ("MAE", "RMSE"):
    print(f"{m} skill: {res[m + '_skill']:+.2%}   CI [{res[m + '_lo']:+.2%}, {res[m + '_hi']:+.2%}]")
print("-> CI entirely above 0: edge is reliable (but may still be small). CI spans 0: cannot claim it.")

# ------------------------------------------------------------- 2. regimes
q_lo, q_hi = (train[LAG1] - train[LAG3]).quantile([0.05, 0.95])
test["mom"] = test[LAG1] - test[LAG3]
test["ex_ante_momentum"] = np.where(test["mom"] >= q_hi, "rising fast (t-3 -> t-1)",
                             np.where(test["mom"] <= q_lo, "falling fast (t-3 -> t-1)", "steady"))
test["ex_ante_level"] = pd.cut(test[LAG1], [-np.inf, 35, 75, 150, np.inf],
                               labels=["lag1 <35", "lag1 35-75", "lag1 75-150", "lag1 >=150"],
                               right=False)
thr = float((train[TARGET] - train[LAG1]).abs().quantile(0.95))
chg = test[TARGET] - test[LAG1]
test["ex_post_change"] = np.where(chg >= thr, "sudden RISE", np.where(chg <= -thr, "sudden FALL", "not sudden"))

print(f"\n=== 2a. EX-ANTE REGIMES (known at forecast time; use these to compare models) ===")
print(f"momentum thresholds from TRAIN: falling <= {q_lo:.1f}, rising >= {q_hi:.1f} ug/m3")
lvl = regime_table(test, "ex_ante_level")
mom = regime_table(test, "ex_ante_momentum")
print(lvl.round(2).to_string(index=False))
print(mom.round(2).to_string(index=False))

print(f"\n=== 2b. EX-POST SUDDEN CHANGES (outcome-defined, |change| >= {thr:.1f}; DESCRIPTIVE ONLY) ===")
post = regime_table(test, "ex_post_change")
print(post.round(2).to_string(index=False))
print("-> Selecting rows by the realised change favours any model that shrinks toward typical levels.")

pd.concat([lvl.assign(family="ex_ante_level"), mom.assign(family="ex_ante_momentum"),
           post.assign(family="ex_post_change")]).to_csv(OUT / "02b_regimes.csv", index=False)

# ------------------------------------------------------------- 3. stations
print("\n=== 3. STATION-LEVEL SKILL, BIAS AND DATA BEHAVIOUR ===")
rows = []
for st, g in test.groupby("station"):
    r = skill_ci(g)
    tr = train[train["station"] == st]
    rows.append({
        "station": st, "n": len(g),
        "MAE_persist": g["ae_p"].mean(), "MAE_model": g["ae_m"].mean(),
        "skill_%": 100 * r["MAE_skill"], "ci_lo_%": 100 * r["MAE_lo"], "ci_hi_%": 100 * r["MAE_hi"],
        "bias_model": g["err_model"].mean(),
        "mean_train": tr[TARGET].mean(), "mean_test": g[TARGET].mean(),
        "repeat_train_%": 100 * (tr[TARGET] == tr[LAG1]).mean(),
        "repeat_test_%": 100 * (g[TARGET] == g[LAG1]).mean(),
    })
stn = pd.DataFrame(rows).sort_values("skill_%")
print(stn.round(2).to_string(index=False))
print("bias_model = mean(actual - predicted); repeat_% = share of hours equal to previous hour.")
stn.to_csv(OUT / "02b_station_skill.csv", index=False)

# ------------------------------------------------------------- 4. Dingling
print("\n=== 4. DINGLING DEEP-DIVE ===")
d = test[test["station"] == "Dingling"].copy()
print("By lag-1 level (ex-ante):")
print(regime_table(d, "ex_ante_level", share=False).round(2).to_string(index=False))
d["month"] = d["timestamp"].dt.to_period("M").astype(str)
m = d.groupby("month").agg(n=("ae_p", "size"), MAE_persist=("ae_p", "mean"), MAE_model=("ae_m", "mean"))
m["model_minus_persist"] = m["MAE_model"] - m["MAE_persist"]
print("\nBy month (positive = model worse):")
print(m.round(2).to_string())

print("\nSaved: outputs/02b_regimes.csv, outputs/02b_station_skill.csv")