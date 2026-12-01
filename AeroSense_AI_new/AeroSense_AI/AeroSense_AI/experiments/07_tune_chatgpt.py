"""
Stage 7: attribution + light tuning, on rolling-origin VALIDATION folds only.

1. Attribution: does E's gain come from wind direction, regional PM2.5, or both?
   (Explanatory only; the final feature set is already fixed to E.)
2. Tuning: small random search for HistGradientBoosting on the E features.
   Pre-set adoption rule: a candidate replaces the default only if its paired MAE change
   vs the default has a 95% CI entirely below 0 AND it is better in >= 3 of 4 folds.

early_stopping is switched OFF explicitly (sklearn's default 'auto' enables it above
10,000 rows using a random 10% holdout), so the iteration count is a tuned choice.
Every frame is filtered to target_time < test cutoff: the test period is never used.
Writes NEW files in outputs/: 07_attribution_h*.csv, 07_tuning_h*.csv,
07_best_params.json, 07_oof_predictions_h*.csv
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import sklearn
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
WIND = ["wd_sin", "wd_cos"]
REGION = ["pm25_region"]
FEATURE_SETS = {
    "A_baseline": BASE,
    "E1_wind_only": BASE + WIND,
    "E2_region_only": BASE + REGION,
    "E_wind+region": BASE + WIND + REGION,
}
FINAL_SET = "E_wind+region"

DEFAULT = dict(max_iter=150, learning_rate=0.1, max_leaf_nodes=31,
               min_samples_leaf=20, l2_regularization=1.0)
SPACE = {
    "learning_rate": [0.03, 0.05, 0.1, 0.15],
    "max_iter": [100, 200, 300],
    "max_leaf_nodes": [15, 31, 63],
    "min_samples_leaf": [20, 50, 100, 200],
    "l2_regularization": [0.0, 1.0, 10.0],
}


def make_model(columns, params):
    cat_mask = [c == "station_code" for c in columns]
    return HistGradientBoostingRegressor(
        early_stopping=False, categorical_features=cat_mask, random_state=42, **params)


def run_cv(d, cols, params, tr_idx, va_idx):
    """Fit on each fold's training rows, predict its validation rows; concatenated in fold order."""
    xc = cols + ["station_code"]
    out = []
    for tr, va in zip(tr_idx, va_idx):
        m = make_model(xc, params)
        m.fit(d.iloc[tr][xc], d.iloc[tr]["y"])
        out.append(m.predict(d.iloc[va][xc]))
    return np.concatenate(out)


def fold_mae(ae, fold):
    return np.array([ae[fold == k].mean() for k in range(1, int(fold.max()) + 1)])


def make_candidates(n, seed=7):
    rng = random.Random(seed)
    seen = {tuple(sorted(DEFAULT.items()))}
    out = [("default", dict(DEFAULT))]
    for _ in range(2000):
        if len(out) >= n + 1:
            break
        p = {k: rng.choice(v) for k, v in SPACE.items()}
        key = tuple(sorted(p.items()))
        if key not in seen:
            seen.add(key)
            out.append((f"cand{len(out)}", p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=F.HORIZONS)
    ap.add_argument("--n-candidates", type=int, default=8)
    ap.add_argument("--skip-attribution", action="store_true")
    args = ap.parse_args()

    print(f"scikit-learn {sklearn.__version__}")
    raw = F.load_raw(RAW)
    feat = F.build_features(raw, fill_limit=None)
    stations = sorted(raw["station"].unique())
    code = {s: i for i, s in enumerate(stations)}
    cutoff = F.test_cutoff(F.horizon_frame(feat, 1))
    folds = F.validation_folds(cutoff)
    print(f"Test cutoff (NOT used here): {cutoff}")

    cfg_path = OUT / "07_best_params.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    cfg.update({"stations": stations, "feature_set": FINAL_SET,
                "features": FEATURE_SETS[FINAL_SET] + ["station_code"],
                "fill_limit": None, "early_stopping": False,
                "validation_cutoff": str(cutoff)})
    cfg.setdefault("horizons", {})

    for h in args.horizons:
        print(f"\n################ HORIZON {h} h ################")
        d = F.horizon_frame(feat, h)
        d = d[d["target_time"] < cutoff].reset_index(drop=True)   # test period excluded
        d["station_code"] = d["station"].map(code)

        tr_idx, va_idx = [], []
        for vs, ve in folds:
            tr = np.flatnonzero((d["target_time"] < vs).to_numpy())
            va = np.flatnonzero(((d["target_time"] >= vs) & (d["target_time"] < ve)).to_numpy())
            assert d.iloc[tr]["target_time"].max() < vs
            tr_idx.append(tr)
            va_idx.append(va)

        dv = d.iloc[np.concatenate(va_idx)]
        y = dv["y"].to_numpy()
        persist = dv["pm25_lag0"].to_numpy()
        fold = np.concatenate([np.full(len(ix), k) for k, ix in enumerate(va_idx, 1)])
        blocks = E.block_ids(dv["target_time"].to_numpy())
        ae_p = np.abs(y - persist)
        fm_p = fold_mae(ae_p, fold)
                # Calculate rising thresholds using each fold's training data only.
        rising_parts = []
        q_hi_by_fold = []

        for tr, va in zip(tr_idx, va_idx):
            q_hi = float(
                (d.iloc[tr]["pm25_lag0"] - d.iloc[tr]["pm25_lag2"]).quantile(0.95)
            )

            val_change = (
                d.iloc[va]["pm25_lag0"] - d.iloc[va]["pm25_lag2"]
            ).to_numpy()

            rising_parts.append(val_change >= q_hi)
            q_hi_by_fold.append(q_hi)

        rising = np.concatenate(rising_parts)

        print(
            f"Validation rows {len(y):,} | "
            f"ex-ante rising rows {int(rising.sum()):,} | "
            f"fold thresholds: {[round(x, 1) for x in q_hi_by_fold]}"
        )

        # ---------------------------------------------------- 1. attribution
        if not args.skip_attribution:
            print(f"\n--- 1. ATTRIBUTION (h={h}, default hyperparameters, early_stopping off) ---")
            ae_by, rows = {}, []
            for name, cols in FEATURE_SETS.items():
                t0 = time.time()
                p = run_cv(d, cols, DEFAULT, tr_idx, va_idx)
                ae = np.abs(y - p)
                ae_by[name] = ae
                s, lo, hi = E.skill_vs_reference(ae, ae_p, blocks)
                row = {"variant": name, "MAE": ae.mean(), "RMSE": float(np.sqrt(np.mean((y - p) ** 2))),
                       "skill_%": 100 * s, "skill_CI": f"[{100 * lo:+.1f},{100 * hi:+.1f}]"}
                if name != "A_baseline":
                    c, clo, chi = E.relative_change(ae, ae_by["A_baseline"], blocks)
                    row["vs_A_%"] = 100 * c
                    row["vs_A_CI"] = f"[{100 * clo:+.2f},{100 * chi:+.2f}]"
                    row["folds_better"] = f"{int((fold_mae(ae, fold) < fold_mae(ae_by['A_baseline'], fold)).sum())}/4"
                rows.append(row)
                print(f"  {name:<16} done in {time.time() - t0:5.1f}s")
            att = pd.DataFrame(rows)
            print(att.round(2).to_string(index=False))
            for part in ("E1_wind_only", "E2_region_only"):
                c, clo, chi = E.relative_change(ae_by[FINAL_SET], ae_by[part], blocks)
                print(f"Full E vs {part}: {100 * c:+.2f}% MAE  CI [{100 * clo:+.2f},{100 * chi:+.2f}]  "
                      f"(negative = full E better)")
            att.to_csv(OUT / f"07_attribution_h{h}.csv", index=False)

        # ---------------------------------------------------- 2. tuning
        print(f"\n--- 2. TUNING on {FINAL_SET} (h={h}) ---")
        cands = make_candidates(args.n_candidates)
        preds, recs = [], []
        for name, params in cands:
            t0 = time.time()
            p = run_cv(d, FEATURE_SETS[FINAL_SET], params, tr_idx, va_idx)
            ae = np.abs(y - p)
            preds.append(p)
            s, _, _ = E.skill_vs_reference(ae, ae_p, blocks, n_boot=200)
            rec = {"horizon": h, "candidate": name, **params, "MAE": ae.mean(),
                   "RMSE": float(np.sqrt(np.mean((y - p) ** 2))), "skill_%": 100 * s,
                   "seconds": time.time() - t0,
                   **{f"fold{k}_MAE": v for k, v in enumerate(fold_mae(ae, fold), 1)}}
            recs.append(rec)
            print(f"  {name:<8} lr={params['learning_rate']:<5} iter={params['max_iter']:<4} "
                  f"leaves={params['max_leaf_nodes']:<3} min_leaf={params['min_samples_leaf']:<4} "
                  f"l2={params['l2_regularization']:<5} MAE={rec['MAE']:.3f} RMSE={rec['RMSE']:.3f} "
                  f"({rec['seconds']:.0f}s)")
        tune = pd.DataFrame(recs)
        tune.to_csv(OUT / f"07_tuning_h{h}.csv", index=False)

        best_i = int(tune["MAE"].idxmin())
        ae_def, ae_best = np.abs(y - preds[0]), np.abs(y - preds[best_i])
        if best_i == 0:
            chosen, note = 0, "default was already the lowest-MAE candidate"
        else:
            c, clo, chi = E.relative_change(ae_best, ae_def, blocks)
            nb = int((fold_mae(ae_best, fold) < fold_mae(ae_def, fold)).sum())
            ok = chi < 0 and nb >= 3
            chosen = best_i if ok else 0
            note = (f"best candidate {cands[best_i][0]}: {100 * c:+.2f}% MAE vs default "
                    f"CI [{100 * clo:+.2f},{100 * chi:+.2f}], better in {nb}/4 folds -> "
                    f"{'ADOPTED' if ok else 'rule not met, default kept'}")
        print(f"\nDecision: {note}")
        name, params = cands[chosen]
        p = preds[chosen]
        ae = np.abs(y - p)

        s, lo, hi = E.skill_vs_reference(ae, ae_p, blocks)
        print(f"Selected '{name}': MAE {ae.mean():.3f}  RMSE {np.sqrt(np.mean((y - p) ** 2)):.3f}  "
              f"skill vs persistence {100 * s:+.1f}% [{100 * lo:+.1f},{100 * hi:+.1f}]")
        print("Per-fold skill vs persistence (%):",
              np.round(100 * (1 - fold_mae(ae, fold) / fm_p), 1))
        rs, rlo, rhi = E.skill_vs_reference(ae[rising], ae_p[rising], blocks[rising])
        print(f"Ex-ante RISING rows: MAE persistence {ae_p[rising].mean():.2f} vs model "
              f"{ae[rising].mean():.2f} -> skill {100 * rs:+.1f}% [{100 * rlo:+.1f},{100 * rhi:+.1f}]")

        oof = dv[["station", "origin", "target_time"]].copy()
        oof["y"], oof["pred"], oof["persist"], oof["fold"] = y, p, persist, fold
        oof.to_csv(OUT / f"07_oof_predictions_h{h}.csv", index=False)

        cfg["horizons"][str(h)] = {
            "candidate": name, "params": params, "decision": note,
            "val_MAE": float(ae.mean()), "val_skill_vs_persistence_pct": float(100 * s)}
        cfg_path.write_text(json.dumps(cfg, indent=2))

    print("\nSaved: outputs/07_best_params.json, 07_tuning_h*.csv, 07_attribution_h*.csv, "
          "07_oof_predictions_h*.csv")


if __name__ == "__main__":
    main()