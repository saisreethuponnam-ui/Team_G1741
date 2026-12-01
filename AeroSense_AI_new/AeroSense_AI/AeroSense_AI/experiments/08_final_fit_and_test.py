"""
Stage 8: final fit on ALL training-period rows + the single planned test evaluation.

* Configuration (features, hyperparameters, fill policy) is read from
  outputs/07_best_params.json. Nothing is tuned or selected here.
* Training rows: target_time < test cutoff. Test rows: target_time >= cutoff.
* Models are saved for the API: models/aerosense_h{1,6,24}.joblib
* A guard file prevents accidental re-runs (re-running with --force means the test
  results are no longer a single, pre-planned evaluation).
Writes NEW files: models/aerosense_h*.joblib, outputs/08_test_results.csv,
outputs/08_test_by_station.csv, outputs/08_test_predictions_h*.csv,
outputs/08_TEST_RUN_DONE.txt
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

from aerosense import evaluation as E
from aerosense import features as F

RAW = ROOT / "dataset" / "processed" / "combined_air_quality.csv"
OLD = ROOT / "dataset" / "processed" / "feature_engineered.csv"
OUT = ROOT / "outputs"
MODELS = ROOT / "models"
GUARD = OUT / "08_TEST_RUN_DONE.txt"
AGE = [f"age_{c.lower()}" for c in F.POLL]
N_BOOT = 1000
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def make_model(columns, params):
    cat_mask = [c == "station_code" for c in columns]
    return HistGradientBoostingRegressor(
        early_stopping=False, categorical_features=cat_mask, random_state=42, **params)


def rmse_skill(se_m, se_r, blocks, n_boot):
    r, lo, hi = E._ratio_with_ci(se_m, se_r, blocks, n_boot)
    return 1 - np.sqrt(r), 1 - np.sqrt(hi), 1 - np.sqrt(lo)


def summarize(label, y, p, ref, blocks, n_boot=N_BOOT):
    ae_m, ae_r = np.abs(y - p), np.abs(y - ref)
    s, lo, hi = E.skill_vs_reference(ae_m, ae_r, blocks, n_boot=n_boot)
    rs, rlo, rhi = rmse_skill((y - p) ** 2, (y - ref) ** 2, blocks, n_boot)
    return {"subset": label, "n": len(y),
            "MAE_persist": ae_r.mean(), "MAE_model": ae_m.mean(),
            "MAE_skill_%": 100 * s, "MAE_CI": f"[{100 * lo:+.1f},{100 * hi:+.1f}]",
            "RMSE_persist": float(np.sqrt(np.mean((y - ref) ** 2))),
            "RMSE_model": float(np.sqrt(np.mean((y - p) ** 2))),
            "RMSE_skill_%": 100 * rs, "RMSE_CI": f"[{100 * rlo:+.1f},{100 * rhi:+.1f}]"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true",
                    help="re-run even though the test period was already scored")
    args = ap.parse_args()
    if GUARD.exists() and not args.force:
        sys.exit(f"The test period was already scored ({GUARD.read_text().strip()}).\n"
                 "Re-running would no longer be a single, pre-planned evaluation. "
                 "Use --force only if you must, and say so in the report.")
    if args.force:
        print("WARNING: --force used. These test results are NOT a single evaluation.\n")

    cfg = json.loads((OUT / "07_best_params.json").read_text())
    stations = cfg["stations"]
    code = {s: i for i, s in enumerate(stations)}
    features = cfg["features"]                       # includes station_code
    missing = [str(h) for h in F.HORIZONS if str(h) not in cfg["horizons"]]
    if missing:
        sys.exit(f"07_best_params.json has no entry for horizons {missing}. Re-run Stage 7.")

    raw = F.load_raw(RAW)
    feat = F.build_features(raw, fill_limit=cfg["fill_limit"])
    cutoff = F.test_cutoff(F.horizon_frame(feat, 1))
    assert str(cutoff) == cfg["validation_cutoff"], "cutoff differs from Stage 7"
    print(f"scikit-learn {sklearn.__version__} | test cutoff {cutoff}")
    MODELS.mkdir(exist_ok=True)

    all_rows, station_rows = [], []
    for h in F.HORIZONS:
        hc = cfg["horizons"][str(h)]
        print(f"\n################ HORIZON {h} h  (config: {hc['candidate']}) ################")
        d = F.horizon_frame(feat, h)
        d["station_code"] = d["station"].map(code)
        tr = d[d["target_time"] < cutoff]
        te = d[d["target_time"] >= cutoff].reset_index(drop=True)
        assert tr["target_time"].max() < cutoff <= te["target_time"].min()
        assert set(tr["target_time"]).isdisjoint(set(te["target_time"]))
        print(f"train rows {len(tr):,} (targets {tr['target_time'].min()} -> {tr['target_time'].max()})")
        print(f"test  rows {len(te):,} (targets {te['target_time'].min()} -> {te['target_time'].max()})")

        # ---------------- fit (training period only) and save
        model = make_model(features, hc["params"])
        model.fit(tr[features], tr["y"])
        joblib.dump({"model": model, "horizon": h, "features": features, "stations": stations,
                     "params": hc["params"], "fill_limit": cfg["fill_limit"],
                     "trained_on": f"target_time < {cutoff}", "train_rows": len(tr),
                     "sklearn_version": sklearn.__version__},
                    MODELS / f"aerosense_h{h}.joblib")

        # ---------------- predict the test period (first and only scoring)
        y = te["y"].to_numpy(float)
        p = model.predict(te[features])
        persist = te["pm25_lag0"].to_numpy(float)
        blocks = E.block_ids(te["target_time"].to_numpy())
        print(f"negative predictions: {(p < 0).mean():.2%} (not clipped in evaluation)")

        # ---------------- subsets (ex-ante unless labelled)
        lag0 = persist
        mom = lag0 - te["pm25_lag2"].to_numpy(float)
        tmom = tr["pm25_lag0"].to_numpy(float) - tr["pm25_lag2"].to_numpy(float)
        q_hi, q_lo = float(np.quantile(tmom, 0.95)), float(np.quantile(tmom, 0.05))
        subsets = {"ALL": np.ones(len(te), dtype=bool)}
        for lab, a, b in [("lag0 <35", -np.inf, 35), ("lag0 35-75", 35, 75),
                          ("lag0 75-150", 75, 150), ("lag0 >=150", 150, np.inf)]:
            subsets[f"ex-ante: {lab}"] = (lag0 >= a) & (lag0 < b)
        subsets[f"ex-ante: rising fast (lag0-lag2 >= {q_hi:.0f}, from training rows)"] = mom >= q_hi
        subsets[f"ex-ante: falling fast (<= {q_lo:.0f}, from training rows)"] = mom <= q_lo
        subsets["ex-ante: a pollutant input stale >24h"] = te[AGE].max(axis=1).to_numpy() > 24
        subsets["DESCRIPTIVE (outcome-defined): actual >= 150"] = y >= 150

        rows = []
        for lab, m in subsets.items():
            if m.sum() < 50:
                continue
            r = summarize(lab, y[m], p[m], persist[m], blocks[m])
            rows.append({"horizon": h, **r})
        res = pd.DataFrame(rows)
        all_rows += rows
        sst = np.sum((y - y.mean()) ** 2)
        print(f"\nTEST RESULTS, h={h}   R2 model {1 - np.sum((y - p) ** 2) / sst:.4f} | "
              f"R2 persistence {1 - np.sum((y - persist) ** 2) / sst:.4f}")
        print(res.drop(columns="horizon").round(2).to_string(index=False))

        # ---------------- per station
        srows = []
        for st in stations:
            m = (te["station"] == st).to_numpy()
            srows.append({"horizon": h, **summarize(st, y[m], p[m], persist[m], blocks[m], n_boot=500)})
        sdf = pd.DataFrame(srows).sort_values("MAE_skill_%")
        station_rows += srows
        print(f"\nPer-station, h={h} (sorted by MAE skill):")
        print(sdf.drop(columns="horizon")[["subset", "n", "MAE_persist", "MAE_model",
                                           "MAE_skill_%", "MAE_CI"]].round(2).to_string(index=False))

        # ---------------- descriptive check of the known Dingling failure (not a decision)
        ev = ((te["station"] == "Dingling") &
              te["target_time"].between("2016-07-12 00:00", "2016-07-13 23:00")).to_numpy()
        print(f"\nDescriptive: Dingling targets on 12-13 Jul 2016 (n={ev.sum()}): "
              f"MAE persistence {np.abs(y[ev] - persist[ev]).mean():.2f} | "
              f"MAE new model {np.abs(y[ev] - p[ev]).mean():.2f}")

        # ---------------- horizon 1 only: old Random Forest on identical rows
        if h == 1:
            try:
                names = joblib.load(MODELS / "feature_names.pkl")
                rf = joblib.load(MODELS / "best_model.pkl")
                old = pd.read_csv(OLD, parse_dates=["timestamp"])
                old = old[old["timestamp"] >= cutoff].copy()
                old["rf_pred"] = rf.predict(old[names])
                mg = te[["station", "target_time"]].merge(
                    old[["station", "timestamp", "rf_pred"]],
                    left_on=["station", "target_time"], right_on=["station", "timestamp"], how="left")
                assert len(mg) == len(te) and mg["rf_pred"].notna().all()
                rfp = mg["rf_pred"].to_numpy(float)
                c, lo, hi = E.relative_change(np.abs(y - p), np.abs(y - rfp), blocks)
                print(f"\nOld Random Forest on the same {len(te):,} rows: "
                      f"MAE {np.abs(y - rfp).mean():.3f} | new model {np.abs(y - p).mean():.3f} | "
                      f"paired change {100 * c:+.2f}% [{100 * lo:+.2f},{100 * hi:+.2f}] (negative = new better)")
                ev_old = np.abs(y[ev] - rfp[ev]).mean()
                print(f"Dingling 12-13 Jul, old Random Forest MAE: {ev_old:.2f}")
            except Exception as exc:
                print(f"\nOld Random Forest comparison skipped: {exc}")

        keep = te[["station", "origin", "target_time", "y", "pm25_lag0"]].copy()
        keep["pred"] = p
        keep["age_max"] = te[AGE].max(axis=1)
        keep.to_csv(OUT / f"08_test_predictions_h{h}.csv", index=False)

    pd.DataFrame(all_rows).to_csv(OUT / "08_test_results.csv", index=False)
    pd.DataFrame(station_rows).to_csv(OUT / "08_test_by_station.csv", index=False)
    GUARD.write_text(f"test period scored at {datetime.now():%Y-%m-%d %H:%M} (force={args.force})\n")
    print("\nSaved: models/aerosense_h1/h6/h24.joblib; outputs/08_test_results.csv, "
          "08_test_by_station.csv, 08_test_predictions_h*.csv, 08_TEST_RUN_DONE.txt")
    print("The test period has now been scored once. Do not tune anything based on it.")


if __name__ == "__main__":
    main()