"""
Stage 6: feature / stale-input-policy ablation on rolling-origin VALIDATION folds.

* Uses only rows whose target time is before the test cutoff. The test period is not used.
* Identical HistGradientBoosting settings for every variant, so differences come from
  features alone.
* Decision rules were fixed before running (see the Stage 6 write-up).
Writes a NEW file: outputs/06_ablation_results.csv
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from aerosense import evaluation as E
from aerosense import features as F

RAW = ROOT / "dataset" / "processed" / "combined_air_quality.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)

BASE = ["pm25_lag0", "pm25_lag2", "pm25_lag5", "pm25_lag23",
        "pm10", "co", "no2", "so2", "o3",
        "temp", "pres", "dewp", "rain", "wspm",
        "pm25_roll3", "pm25_roll6", "pm25_roll24",
        "hour_sin", "hour_cos", "month_sin", "month_cos"]
COPOLL = ["pm10", "co", "no2", "so2", "o3"]
AGE = [f"age_{c}" for c in COPOLL]
WIND = ["wd_sin", "wd_cos"]
REGION = ["pm25_region"]
AGE_CAP = 48.0

# name -> (numeric features, fill_limit)   station is added to every variant
VARIANTS = {
    "A_baseline":        (BASE, None),
    "B_fill24+age":      (BASE + AGE, 24),
    "C_drop_o3":         ([f for f in BASE if f != "o3"], None),
    "D_no_copollutants": ([f for f in BASE if f not in COPOLL], None),
    "E_wind+region":     (BASE + WIND + REGION, None),
}


def make_model(columns):
    cat_mask = [c == "station_code" for c in columns]
    return HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.1, max_leaf_nodes=31,
        l2_regularization=1.0, categorical_features=cat_mask, random_state=42)


def fold_mae(ae, fold):
    return np.array([ae[fold == k].mean() for k in range(1, int(fold.max()) + 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=F.HORIZONS)
    args = ap.parse_args()

    raw = F.load_raw(RAW)
    feat = {None: F.build_features(raw, None), 24: F.build_features(raw, 24)}
    stations = sorted(raw["station"].unique())
    code = {s: i for i, s in enumerate(stations)}
    cutoff = F.test_cutoff(F.horizon_frame(feat[None], 1))
    folds = F.validation_folds(cutoff)
    print(f"Test cutoff (NOT used here): {cutoff}")
    for i, (vs, ve) in enumerate(folds, 1):
        print(f"  fold {i}: validate {vs.date()} -> {ve.date()}")

    all_rows, fold_rows = [], []
    for h in args.horizons:
        print(f"\n################ HORIZON {h} h ################")
        frames = {lim: F.horizon_frame(feat[lim], h) for lim in feat}
        d0, d24 = frames[None], frames[24]
        assert d0[["station", "origin"]].equals(d24[["station", "origin"]]), \
            "variants must be evaluated on identical rows"
        for fr in frames.values():
            fr["station_code"] = fr["station"].map(code)
            for c in AGE:
                fr[c] = fr[c].clip(upper=AGE_CAP)

        pre = d0[d0["target_time"] < cutoff]
        q_hi = float((pre["pm25_lag0"] - pre["pm25_lag2"]).quantile(0.95))

        meta = {k: [] for k in ["target_time", "fold", "y", "persist", "roll24", "stale", "rising"]}
        store = {v: {"ae": [], "se": []} for v in VARIANTS}

        for i, (vs, ve) in enumerate(folds, 1):
            tr = (d0["target_time"] < vs).to_numpy()
            va = ((d0["target_time"] >= vs) & (d0["target_time"] < ve)).to_numpy()
            assert d0.loc[tr, "target_time"].max() < vs
            assert d0.loc[va, "target_time"].max() < cutoff
            v0 = d0[va]
            y = v0["y"].to_numpy()
            meta["target_time"].append(v0["target_time"].to_numpy())
            meta["fold"].append(np.full(len(v0), i))
            meta["y"].append(y)
            meta["persist"].append(v0["pm25_lag0"].to_numpy())
            meta["roll24"].append(v0["pm25_roll24"].to_numpy())
            meta["stale"].append((v0[AGE].max(axis=1) > 24).to_numpy())
            meta["rising"].append(((v0["pm25_lag0"] - v0["pm25_lag2"]) >= q_hi).to_numpy())

            for name, (cols, lim) in VARIANTS.items():
                t0 = time.time()
                src = frames[lim]
                xc = cols + ["station_code"]
                model = make_model(xc)
                model.fit(src.loc[tr, xc], src.loc[tr, "y"])
                p = model.predict(src.loc[va, xc])
                err = y - p
                store[name]["ae"].append(np.abs(err))
                store[name]["se"].append(err ** 2)
                print(f"  h={h} fold {i} {name:<18} n_train={tr.sum():>7,} "
                      f"n_val={va.sum():>6,}  {time.time() - t0:5.1f}s")

        cat = lambda k: np.concatenate(meta[k])
        tt, fold, y = cat("target_time"), cat("fold"), cat("y")
        persist, roll24 = cat("persist"), cat("roll24")
        stale, rising = cat("stale"), cat("rising")
        blocks = E.block_ids(tt)
        ae_p, ae_r = np.abs(y - persist), np.abs(y - roll24)
        fm_p = fold_mae(ae_p, fold)

        def summarise(name, ae, se, base=None):
            s, lo, hi = E.skill_vs_reference(ae, ae_p, blocks)
            row = {"horizon": h, "variant": name, "MAE": ae.mean(),
                   "RMSE": float(np.sqrt(se.mean())),
                   "skill_vs_persist_%": 100 * s,
                   "skill_CI": f"[{100 * lo:+.1f},{100 * hi:+.1f}]",
                   "p99_AE": float(np.percentile(ae, 99)),
                   "MAE_rising": ae[rising].mean(),
                   "MAE_stale24": ae[stale].mean() if stale.any() else np.nan}
            if base is not None:
                d, dlo, dhi = E.relative_change(ae, base, blocks)
                row["vs_A_%"] = 100 * d
                row["vs_A_CI"] = f"[{100 * dlo:+.2f},{100 * dhi:+.2f}]"
                row["folds_better_than_A"] = f"{int((fold_mae(ae, fold) < fold_mae(base, fold)).sum())}/{len(fm_p)}"
            all_rows.append(row)
            fold_rows.append({"horizon": h, "variant": name,
                              **{f"fold{k + 1}_skill_%": 100 * (1 - fold_mae(ae, fold)[k] / fm_p[k])
                                 for k in range(len(fm_p))}})
            return row

        print(f"\n=== RESULTS, horizon {h} h  (validation rows: {len(y):,}; "
              f"stale>24h rows: {int(stale.sum()):,}; ex-ante rising rows (lag0-lag2 >= {q_hi:.1f}): {int(rising.sum()):,}) ===")
        summarise("ref: persistence", ae_p, ae_p ** 2)
        summarise("ref: mean of last 24h", ae_r, ae_r ** 2)
        base_ae = np.concatenate(store["A_baseline"]["ae"])
        for name in VARIANTS:
            ae = np.concatenate(store[name]["ae"])
            se = np.concatenate(store[name]["se"])
            summarise(name, ae, se, base=None if name == "A_baseline" else base_ae)

        res = pd.DataFrame([r for r in all_rows if r["horizon"] == h]).drop(columns="horizon")
        print(res.round(2).to_string(index=False))
        fr = pd.DataFrame([r for r in fold_rows if r["horizon"] == h]).drop(columns="horizon")
        print(f"\nPer-fold MAE skill vs persistence, h={h} (positive = better than persistence):")
        print(fr.round(1).to_string(index=False))
        del frames, d0, d24

    pd.DataFrame(all_rows).to_csv(OUT / "06_ablation_results.csv", index=False)
    print("\nSaved: outputs/06_ablation_results.csv")


if __name__ == "__main__":
    main()