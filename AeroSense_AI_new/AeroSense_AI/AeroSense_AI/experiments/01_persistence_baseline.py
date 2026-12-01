"""
Stage 1: Pipeline audit + persistence baseline for AeroSense AI.

Reads the feature-engineered CSV (auto-detected), audits split/lag/rolling
correctness, then compares persistence, seasonal-naive and the saved model
on a chronological split with ONE shared cutoff timestamp for all stations.
Writes outputs/baseline_results.csv and outputs/baseline_by_station.csv.
"""
import os
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
OUT_DIR.mkdir(exist_ok=True)

TEST_FRACTION = 0.20
HIGH_THRESHOLD = 150.0  # ug/m3, "heavy pollution" band in the Chinese AQI scheme
SKIP_DIRS = {"venv", ".venv", "env", "site-packages", ".git", "__pycache__", "node_modules"}


# ----------------------------------------------------------------- helpers
def norm(name):
    """'PM2.5_lag_1' -> 'pm25lag1' so column detection is case/punctuation proof."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def pick(df, *names):
    lookup = {norm(c): c for c in df.columns}
    for n in names:
        if n in lookup:
            return lookup[n]
    return None


def find_feature_files():
    found = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for f in filenames:
            if not f.lower().endswith(".csv"):
                continue
            p = Path(dirpath) / f
            try:
                cols = pd.read_csv(p, nrows=0).columns
            except Exception:
                continue
            if {"pm25lag1", "pm25lag24"} <= {norm(c) for c in cols}:
                found.append(p)
    return sorted(found, key=lambda p: p.stat().st_size, reverse=True)


def build_timestamp(df):
    c = pick(df, "timestamp", "datetime", "datetimeindex", "date", "time")
    if c:
        return pd.to_datetime(df[c])
    parts = [pick(df, k) for k in ("year", "month", "day", "hour")]
    if all(parts):
        return pd.to_datetime(
            dict(year=df[parts[0]], month=df[parts[1]], day=df[parts[2]], hour=df[parts[3]])
        )
    sys.exit(f"Could not find a timestamp. Columns are:\n{list(df.columns)}")


def metrics(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    e = y - p
    sst = np.sum((y - y.mean()) ** 2)
    return {
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "R2": float(1 - np.sum(e ** 2) / sst) if sst > 0 else np.nan,
    }


# ----------------------------------------------------------------- audits
def audit_split(df, station):
    print("\n=== AUDIT 1: split design ===")
    ts_unique = np.sort(df["_ts"].unique())
    cutoff = ts_unique[int(len(ts_unique) * (1 - TEST_FRACTION))]
    print(f"Timestamp-based cutoff (shared by all stations): {pd.Timestamp(cutoff)}")

    tmp = df.sort_values([station, "_ts"])
    tail = tmp.tail(int(len(tmp) * TEST_FRACTION))
    print("\nIf the 80/20 split had been done by ROW POSITION on station-sorted data,")
    print("the 'test set' would contain only these stations:")
    print(tail[station].value_counts().to_string())
    print("-> If your training script did that, your test set was NOT 'the last 20% of time'.")
    return cutoff


def audit_lag_alignment(df, target, lag1, station):
    print("\n=== AUDIT 2: is pm25_lag_1 really PM2.5 exactly 1 hour earlier? ===")
    dups = int(df.duplicated([station, "_ts"]).sum())
    print(f"Duplicate (station, timestamp) rows: {dups}")
    prev = df[[station, "_ts", target]].drop_duplicates([station, "_ts"]).copy()
    prev["_ts"] = prev["_ts"] + pd.Timedelta(hours=1)
    prev = prev.rename(columns={target: "_actual_prev"})
    m = df[[station, "_ts", lag1]].merge(prev, on=[station, "_ts"], how="left")
    has_prev = m["_actual_prev"].notna()
    match = (m.loc[has_prev, lag1] - m.loc[has_prev, "_actual_prev"]).abs() < 1e-3
    print(f"Rows where an actual reading at t-1h exists : {has_prev.mean():.2%}")
    print(f"  of those, lag_1 equals that reading       : {match.mean():.2%}")
    print(f"Rows where NO reading exists at t-1h        : {(~has_prev).sum():,} "
          f"({(~has_prev).mean():.2%})")
    print("-> Ideal: ~100% match, and the 'no reading' rows are few. Many such rows mean lag_1")
    print("   was filled from an older value, so 'lag 1' is not always 1 hour.")


def audit_rolling(df, target, station):
    print("\n=== AUDIT 3: does the 3h rolling mean include the current (target) hour? ===")
    roll = None
    for c in df.columns:
        n = norm(c)
        if n.startswith("pm25") and "roll" in n and re.search(r"(?<!\d)3(?!\d)", n):
            roll = c
            break
    if roll is None:
        print("Could not auto-detect the 3h rolling column; skipping (tell me its name).")
        return
    ok_clean, ok_leaky = [], []
    for _, g in df.groupby(station):
        g = g.drop_duplicates("_ts").set_index("_ts").sort_index()
        full = pd.date_range(g.index.min(), g.index.max(), freq="h")
        s = g[target].reindex(full)
        clean = s.shift(1).rolling(3, min_periods=1).mean().reindex(g.index)
        leaky = s.rolling(3, min_periods=1).mean().reindex(g.index)
        ok_clean.append(((g[roll] - clean).abs() < 1e-3))
        ok_leaky.append(((g[roll] - leaky).abs() < 1e-3))
    print(f"Column checked: {roll}")
    print(f"Matches 'past-only' rolling mean (t-3..t-1)      : {pd.concat(ok_clean).mean():.2%}")
    print(f"Matches 'includes current hour' rolling mean (LEAK): {pd.concat(ok_leaky).mean():.2%}")
    print("-> Want: high first number, near-zero second. High second number = target leakage.")


def audit_features():
    print("\n=== AUDIT 4: what does the model actually see? ===")
    fpath = MODEL_DIR / "feature_names.pkl"
    if not fpath.exists():
        print("models/feature_names.pkl not found; skipping.")
        return None
    names = list(joblib.load(fpath))
    print(f"{len(names)} features:")
    print(names)
    safe = ("lag", "roll", "sin", "cos")
    suspicious = [f for f in names if not any(k in norm(f) for k in safe)]
    print("\nFeatures that are NOT lag/rolling/cyclic (possible same-hour measurements):")
    print(suspicious if suspicious else "none")
    print("-> Same-hour PM10/CO/NO2/SO2/O3 at time t make this a NOWCAST, not a forecast.")
    return names


# ----------------------------------------------------------------- main
def main():
    files = find_feature_files()
    if not files:
        sys.exit("No CSV containing pm25_lag_1 and pm25_lag_24 found under the project folder.")
    path = files[0]
    print(f"Using feature file: {path}")
    if len(files) > 1:
        print("Other candidates (ignored):", [str(p) for p in files[1:]])

    df = pd.read_csv(path)
    print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")

    target = pick(df, "pm25")
    lag1 = pick(df, "pm25lag1")
    lag24 = pick(df, "pm25lag24")
    station = pick(df, "station")
    missing = [n for n, v in [("pm25", target), ("pm25_lag_1", lag1),
                              ("pm25_lag_24", lag24), ("station", station)] if v is None]
    if missing:
        sys.exit(f"Could not find columns {missing}. Columns are:\n{list(df.columns)}")

    df["_ts"] = build_timestamp(df)
    df = df.sort_values(["_ts", station]).reset_index(drop=True)
    print(f"Time range: {df['_ts'].min()} -> {df['_ts'].max()}")

    cutoff = audit_split(df, station)
    audit_lag_alignment(df, target, lag1, station)
    audit_rolling(df, target, station)
    feature_names = audit_features()

    # ---- chronological split, one cutoff for all stations ----
    train = df[df["_ts"] < cutoff]
    test = df[df["_ts"] >= cutoff].copy()
    print("\n=== SPLIT USED FOR BASELINES ===")
    print(f"Train: {len(train):,} rows  {train['_ts'].min()} -> {train['_ts'].max()}")
    print(f"Test : {len(test):,} rows  {test['_ts'].min()} -> {test['_ts'].max()}")
    print(f"Stations in test: {test[station].nunique()} | in train: {train[station].nunique()}")

    y = test[target].to_numpy(float)
    preds = {
        "Persistence (t-1)": test[lag1].to_numpy(float),
        "Seasonal naive (t-24)": test[lag24].to_numpy(float),
    }

    # ---- saved model on the same rows ----
    model_pred = None
    mpath = MODEL_DIR / "best_model.pkl"
    if mpath.exists() and feature_names:
        try:
            t0 = time.time()
            model = joblib.load(mpath)
            if hasattr(model, "n_jobs"):
                model.n_jobs = -1
            absent = [f for f in feature_names if f not in test.columns]
            if absent:
                print(f"\nModel skipped, features missing from file: {absent}")
            else:
                model_pred = model.predict(test[feature_names])
                preds["Saved best_model.pkl"] = np.asarray(model_pred, dtype=float)
                print(f"\nModel predictions done in {time.time() - t0:.1f}s")
        except Exception as exc:
            print(f"\nCould not run saved model: {exc}")

    # ---- subsets ----
    delta_train = (train[target] - train[lag1]).abs()
    sudden_thr = float(delta_train.quantile(0.95))
    subsets = {
        "ALL": np.ones(len(test), dtype=bool),
        f"HIGH (>= {HIGH_THRESHOLD:.0f})": y >= HIGH_THRESHOLD,
        f"SUDDEN (|dPM2.5| >= {sudden_thr:.1f})": np.abs(y - test[lag1].to_numpy(float)) >= sudden_thr,
    }

    rows = []
    for name, p in preds.items():
        for sname, mask in subsets.items():
            r = metrics(y[mask], p[mask])
            rows.append({"predictor": name, "subset": sname, "n": int(mask.sum()), **r})
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "baseline_results.csv", index=False)

    print("\n=== RESULTS (test period) ===")
    print(res.round(3).to_string(index=False))
    print("\nNote: R2 inside HIGH/SUDDEN subsets is not meaningful (restricted range); focus on MAE/RMSE there.")
    print("Note: persistence error on SUDDEN rows equals |change| by construction; that is why it is the hard case.")

    if model_pred is not None:
        for sname in subsets:
            base = res[(res.predictor == "Persistence (t-1)") & (res.subset == sname)]["MAE"].iloc[0]
            mod = res[(res.predictor == "Saved best_model.pkl") & (res.subset == sname)]["MAE"].iloc[0]
            print(f"MAE skill vs persistence [{sname}]: {1 - mod / base:+.1%}")
        print("(skill = 1 - MAE_model / MAE_persistence. 0% = no better than persistence.)")

    # ---- station-wise ----
    srows = []
    for st, g in test.groupby(station):
        idx = test.index.get_indexer(g.index)
        row = {"station": st, "n": len(g),
               "MAE_persistence": metrics(y[idx], preds["Persistence (t-1)"][idx])["MAE"]}
        if model_pred is not None:
            row["MAE_model"] = metrics(y[idx], preds["Saved best_model.pkl"][idx])["MAE"]
        srows.append(row)
    sdf = pd.DataFrame(srows)
    sdf.to_csv(OUT_DIR / "baseline_by_station.csv", index=False)
    print("\n=== PER-STATION MAE ===")
    print(sdf.round(3).to_string(index=False))

    prior = OUT_DIR / "model_comparison.csv"
    if prior.exists():
        print("\n=== Your earlier reported results (outputs/model_comparison.csv) ===")
        print(pd.read_csv(prior).to_string(index=False))

    print("\nSaved: outputs/baseline_results.csv, outputs/baseline_by_station.csv")


if __name__ == "__main__":
    main()