"""
Stage 10B: explainability for the final models (h = 1, 6, 24).

1. Reproduction check: saved model + shared feature builder reproduce the saved test predictions.
2. Grouped permutation importance (test period; descriptive, nothing is tuned from it).
3. SHAP via the model-agnostic permutation explainer (global + 3 local cases), if shap is installed.

Explains the MODEL's behaviour, not atmospheric causes.
Writes NEW files: outputs/10b_importance_h*.csv, 10b_shap_global_h*.csv, 10b_shap_local_h*.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from aerosense import features as F

RAW = ROOT / "dataset" / "processed" / "combined_air_quality.csv"
OUT = ROOT / "outputs"
MODELS = ROOT / "models"
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)

GROUPS = {
    "recent PM2.5 history": ["pm25_lag0", "pm25_lag2", "pm25_lag5", "pm25_lag23",
                             "pm25_roll3", "pm25_roll6", "pm25_roll24"],
    "co-pollutants (PM10,CO,NO2,SO2,O3)": ["pm10", "co", "no2", "so2", "o3"],
    "weather (temp,pres,dewp,rain,wind speed)": ["temp", "pres", "dewp", "rain", "wspm"],
    "wind direction": ["wd_sin", "wd_cos"],
    "regional mean PM2.5": ["pm25_region"],
    "calendar (target hour/month)": ["hour_sin", "hour_cos", "month_sin", "month_cos"],
    "station": ["station_code"],
}
CASES = [("Wanshouxigong", "2017-01-28 01:00", "28 Jan 2017 network-wide surge"),
         ("Dingling", "2016-07-12 16:00", "Dingling 12 Jul 2016 (old model failed here)")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-shap", action="store_true")
    ap.add_argument("--n-global", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()

    shap = None
    if not a.no_shap:
        try:
            import shap
            print(f"shap {shap.__version__}")
        except ImportError:
            print("shap not installed -> skipping SHAP (run: pip install shap)")

    cfg = json.loads((OUT / "07_best_params.json").read_text())
    raw = F.load_raw(RAW)
    feat = F.build_features(raw, fill_limit=cfg["fill_limit"])
    cutoff = F.test_cutoff(F.horizon_frame(feat, 1))
    rng = np.random.default_rng(42)

    for h in F.HORIZONS:
        print(f"\n################ HORIZON {h} h ################")
        b = joblib.load(MODELS / f"aerosense_h{h}.joblib")
        model, feats, stations = b["model"], b["features"], b["stations"]
        allg = [c for g in GROUPS.values() for c in g]
        assert sorted(allg) == sorted(feats), "feature groups do not cover the model features"
        code = {s: i for i, s in enumerate(stations)}
        d = F.horizon_frame(feat, h)
        d["station_code"] = d["station"].map(code)
        tr = d[d["target_time"] < cutoff]
        te = d[d["target_time"] >= cutoff].reset_index(drop=True)
        te["pred"] = model.predict(te[feats])
        y = te["y"].to_numpy(float)

        # ---- 1. reproduction check
        saved = pd.read_csv(OUT / f"08_test_predictions_h{h}.csv", parse_dates=["origin"])
        mg = te[["station", "origin", "pred"]].merge(
            saved[["station", "origin", "pred"]], on=["station", "origin"], suffixes=("", "_saved"))
        print(f"Reproduction: {len(mg):,} of {len(te):,} rows matched; "
              f"max |new - saved prediction| = {(mg['pred'] - mg['pred_saved']).abs().max():.2e}")

        # ---- 2. grouped permutation importance
        base = np.abs(y - te["pred"].to_numpy()).mean()
        rows = []
        for g, cols in GROUPS.items():
            deltas = []
            for _ in range(a.repeats):
                X = te[feats].copy()
                X[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
                deltas.append(np.abs(y - model.predict(X)).mean() - base)
            rows.append({"group": g, "MAE_increase": np.mean(deltas),
                         "increase_%_of_MAE": 100 * np.mean(deltas) / base,
                         "spread": np.std(deltas)})
        imp = pd.DataFrame(rows).sort_values("MAE_increase", ascending=False)
        print(f"\nGrouped permutation importance (test MAE {base:.2f}; shuffling a group raises MAE by):")
        print(imp.round(2).to_string(index=False))
        imp.to_csv(OUT / f"10b_importance_h{h}.csv", index=False)

        if shap is None:
            continue

        # ---- 3. SHAP (model-agnostic permutation explainer)
        t0 = time.time()
        bg = tr[feats].sample(100, random_state=42).to_numpy(float)
        masker = shap.maskers.Independent(bg, max_samples=100)

        def f(X):
            return model.predict(pd.DataFrame(X, columns=feats).astype({"station_code": int}))

        expl = shap.Explainer(f, masker, algorithm="permutation", feature_names=feats, seed=42)
        max_evals = 6 * len(feats) + 1

        gi = np.sort(rng.choice(len(te), size=min(a.n_global, len(te)), replace=False))
        sv = expl(te.iloc[gi][feats].to_numpy(float), max_evals=max_evals, silent=True)
        add = np.abs(sv.base_values + sv.values.sum(axis=1) - f(te.iloc[gi][feats].to_numpy(float)))
        print(f"\nSHAP global on {len(gi)} random test rows ({time.time() - t0:.0f}s). "
              f"Additivity check max |base + sum(SHAP) - prediction| = {add.max():.2e}")
        gdf = pd.DataFrame({"feature": feats, "mean_abs_shap": np.abs(sv.values).mean(axis=0)}) \
            .sort_values("mean_abs_shap", ascending=False)
        print("Top 10 features by mean |SHAP| (ug/m3):")
        print(gdf.head(10).round(2).to_string(index=False))
        gs = pd.DataFrame({g: sv.values[:, [feats.index(c) for c in cols]].sum(axis=1)
                           for g, cols in GROUPS.items()})
        grp = gs.abs().mean().sort_values(ascending=False).rename("mean_abs_group_shap")
        print("\nBy feature group (SHAP summed within group per row, then mean |.|):")
        print(grp.round(2).to_string())
        gdf.to_csv(OUT / f"10b_shap_global_h{h}.csv", index=False)

        # ---- local cases
        cases = []
        for st, t, lab in CASES:
            m = (te["station"] == st) & (te["target_time"] == pd.Timestamp(t))
            if m.any():
                cases.append((lab, int(np.flatnonzero(m.to_numpy())[0])))
            else:
                print(f"(case skipped, no eligible row: {st} {t})")
        err = np.abs(y - te["pred"].to_numpy())
        cases.append(("typical hour (error closest to the median)", int(np.argmin(np.abs(err - np.median(err))))))
        loc_rows = []
        for lab, i in cases:
            r = te.iloc[[i]]
            s1 = expl(r[feats].to_numpy(float), max_evals=max_evals, silent=True)
            vals = s1.values[0]
            print(f"\n--- LOCAL: {lab} | {r['station'].iloc[0]} target {r['target_time'].iloc[0]} "
                  f"(origin {r['origin'].iloc[0]}) ---")
            print(f"actual {r['y'].iloc[0]:.0f} | last reading (persistence) {r['pm25_lag0'].iloc[0]:.0f} | "
                  f"model {r['pred'].iloc[0]:.1f} | SHAP baseline (avg. background prediction) {s1.base_values[0]:.1f}")
            top = np.argsort(-np.abs(vals))[:6]
            for j in top:
                print(f"   {feats[j]:<14} value {r[feats[j]].iloc[0]:>9.2f}   contribution {vals[j]:+8.1f}")
            gl = {g: float(vals[[feats.index(c) for c in cols]].sum()) for g, cols in GROUPS.items()}
            print("   by group:", {k: round(v, 1) for k, v in sorted(gl.items(), key=lambda kv: -abs(kv[1]))[:4]})
            for j in range(len(feats)):
                loc_rows.append({"case": lab, "station": r["station"].iloc[0], "target_time": r["target_time"].iloc[0],
                                 "feature": feats[j], "value": r[feats[j]].iloc[0], "shap": vals[j]})
        pd.DataFrame(loc_rows).to_csv(OUT / f"10b_shap_local_h{h}.csv", index=False)

    print("\nDone. Importance and SHAP describe model behaviour on the test period; they are not causal.")


if __name__ == "__main__":
    main()