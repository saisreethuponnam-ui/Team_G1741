"""
Stage 9: residual-based pollution-episode detection + raw-data sensor QC (h=1 model).

Calibration (per-level-band median/MAD, flag thresholds, severity grades) uses ONLY the
Stage 7 out-of-fold training-period predictions. The test predictions (Stage 8) are
used only to APPLY the frozen calibration. Nothing here is tuned on the test period.

Labels are hypotheses: no ground truth exists, so precision/recall cannot be computed.

Writes NEW files in outputs/: 09_calibration.json, 09_episodes_oof.csv,
09_episodes_test.csv, 09_test_scored.csv, 09_qc_gaps.csv, 09_network_events_test.csv
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from aerosense import features as F

RAW = ROOT / "dataset" / "processed" / "combined_air_quality.csv"
OUT = ROOT / "outputs"
BAND_EDGES = [-np.inf, 35, 75, 150, np.inf]
BAND_NAMES = ["<35", "35-75", "75-150", ">=150"]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


# ------------------------------------------------------------------ QC from raw data
def same_run_length(raw):
    """For each row: how many consecutive hours (ending here) PM2.5 has had the same value."""
    out = np.ones(len(raw), dtype=int)
    for _, idx in raw.groupby("station").indices.items():
        s = raw["PM2.5"].iloc[idx]
        new = (s != s.shift()) | s.isna()
        out[idx] = (s.groupby(new.cumsum()).cumcount() + 1).to_numpy()
    return out


def gap_table(raw, min_hours=6):
    rows = []
    for st, g in raw.groupby("station"):
        m = g["PM2.5"].isna().to_numpy()
        d = np.diff(np.r_[False, m, False].astype(int))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0] - 1
        ts = g["timestamp"].to_numpy()
        for s, e in zip(starts, ends):
            if e - s + 1 >= min_hours:
                rows.append({"station": st, "start": pd.Timestamp(ts[s]),
                             "end": pd.Timestamp(ts[e]), "hours": int(e - s + 1)})
    return pd.DataFrame(rows)


def prepare(df, qc, age):
    n = len(df)
    df = df.drop(columns=[c for c in ("age_max",) if c in df.columns])
    df = df.merge(qc, on=["station", "target_time"], how="left")
    df = df.merge(age, on=["station", "origin"], how="left")
    assert len(df) == n and df["same_run"].notna().all(), "QC merge changed or missed rows"
    df["resid"] = df["y"] - df["pred"]
    df["band"] = pd.cut(df["lag0"], BAND_EDGES, labels=range(4), right=False).astype(int)
    return df


# ------------------------------------------------------------------ calibration
def calibrate(oof):
    cal = {}
    for b in range(4):
        r = oof.loc[oof["band"] == b, "resid"]
        med = float(r.median())
        mad = float((r - med).abs().median())
        cal[b] = {"band": BAND_NAMES[b], "n": int(len(r)), "median": med,
                  "scale": 1.4826 * mad, "std": float(r.std())}
    return cal


def add_z(df, cal):
    med = df["band"].map({b: c["median"] for b, c in cal.items()})
    sc = df["band"].map({b: c["scale"] for b, c in cal.items()})
    df["z"] = (df["resid"] - med) / sc
    return df


def add_flags(df, tp, tn, flat_hours):
    df["flag_pos"] = df["z"] >= tp
    df["flag_neg"] = df["z"] <= tn
    df["conc_pos"] = df.groupby("target_time")["flag_pos"].transform("sum")
    df["conc_neg"] = df.groupby("target_time")["flag_neg"].transform("sum")
    df["qc_flat"] = df["same_run"] >= flat_hours
    df["qc_stale"] = df["age_max"] > 24
    df["qc_any"] = df["qc_flat"] | df["qc_pm10"] | df["qc_stale"]
    return df


# ------------------------------------------------------------------ episodes
def episodes(df, sign, max_gap):
    flag, conc = ("flag_pos", "conc_pos") if sign == "positive" else ("flag_neg", "conc_neg")
    f = df.loc[df[flag], ["station", "target_time", "y", "resid", "z", "qc_any", conc]]
    f = f.rename(columns={conc: "conc"}).sort_values(["station", "target_time"]).copy()
    if f.empty:
        return pd.DataFrame()
    step = f.groupby("station")["target_time"].diff()
    f["ep"] = (step.isna() | (step > pd.Timedelta(hours=max_gap + 1))).cumsum()
    f["abs_r"], f["abs_z"] = f["resid"].abs(), f["z"].abs()
    ep = f.groupby("ep").agg(
        station=("station", "first"), start=("target_time", "min"), end=("target_time", "max"),
        n_flagged_hours=("z", "size"), peak_abs_z=("abs_z", "max"),
        peak_abs_resid=("abs_r", "max"), severity=("abs_r", "sum"),
        peak_actual=("y", "max"), qc_fraction=("qc_any", "mean"),
        max_concurrent=("conc", "max")).reset_index(drop=True)
    ep["sign"] = sign
    ep["duration_h"] = (ep["end"] - ep["start"]).dt.total_seconds() / 3600 + 1
    return ep


def label(ep, sev_q, regional_min):
    if ep.empty:
        return ep
    q50 = ep["sign"].map({s: v["q50"] for s, v in sev_q.items()})
    q90 = ep["sign"].map({s: v["q90"] for s, v in sev_q.items()})
    ep["grade"] = np.where(ep["severity"] >= q90, "severe",
                           np.where(ep["severity"] >= q50, "moderate", "mild"))
    regional = ep["max_concurrent"] >= regional_min
    pos = ep["sign"] == "positive"
    ep["category"] = np.select(
        [ep["qc_fraction"] >= 0.5, pos & regional, pos & ~regional, ~pos & regional],
        ["possible data-quality / input issue", "possible regional pollution surge",
         "possible local surge (unexplained)",
         "unexpected regional drop (possible model over-prediction)"],
        default="unexpected local drop (possible sensor or model issue)")
    return ep


def network_events(df, regional_min, max_gap):
    t = df.loc[df["conc_pos"] >= regional_min].groupby("target_time")["conc_pos"].first().sort_index()
    if t.empty:
        return pd.DataFrame()
    d = pd.DataFrame({"t": t.index, "conc": t.to_numpy()})
    gap = d["t"].diff()
    d["ev"] = (gap.isna() | (gap > pd.Timedelta(hours=max_gap + 1))).cumsum()
    ev = d.groupby("ev").agg(start=("t", "min"), end=("t", "max"), hours=("t", "size"),
                             peak_stations=("conc", "max")).reset_index(drop=True)
    return ev.sort_values(["peak_stations", "hours"], ascending=False)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flag-quantile", type=float, default=0.99)
    ap.add_argument("--max-gap", type=int, default=2)
    ap.add_argument("--min-hours", type=int, default=2)
    ap.add_argument("--flat-hours", type=int, default=6)
    ap.add_argument("--regional-min", type=int, default=6)
    a = ap.parse_args()

    raw = F.load_raw(RAW)
    qc = raw[["station", "timestamp"]].rename(columns={"timestamp": "target_time"}).copy()
    qc["same_run"] = same_run_length(raw)
    qc["qc_pm10"] = (raw["PM10"].notna() & (raw["PM2.5"] > raw["PM10"])).to_numpy()
    feat = F.build_features(raw, fill_limit=None)
    age = feat[["station", "origin"]].copy()
    age["age_max"] = feat[[f"age_{c.lower()}" for c in F.POLL]].max(axis=1)

    oof = pd.read_csv(OUT / "07_oof_predictions_h1.csv", parse_dates=["origin", "target_time"])
    oof = oof.rename(columns={"persist": "lag0"})
    test = pd.read_csv(OUT / "08_test_predictions_h1.csv", parse_dates=["origin", "target_time"])
    test = test.rename(columns={"pm25_lag0": "lag0"})
    oof, test = prepare(oof, qc, age), prepare(test, qc, age)
    print(f"Calibration (out-of-fold, training period): {len(oof):,} rows, "
          f"{oof['target_time'].min().date()} -> {oof['target_time'].max().date()}")
    print(f"Application (test period): {len(test):,} rows, "
          f"{test['target_time'].min().date()} -> {test['target_time'].max().date()}")

    # ---- calibration
    cal = calibrate(oof)
    oof, test = add_z(oof, cal), add_z(test, cal)
    tp = float(oof["z"].quantile(a.flag_quantile))
    tn = float(oof["z"].quantile(1 - a.flag_quantile))
    oof, test = (add_flags(x, tp, tn, a.flat_hours) for x in (oof, test))

    print("\n=== 1. CALIBRATION BY LEVEL BAND (residual = actual - predicted, ug/m3) ===")
    print(pd.DataFrame(cal).T.round(2).to_string())
    r = oof["resid"]
    print(f"\nOOF residual excess kurtosis: {r.kurt():.1f} (0 = Gaussian). "
          f"Share beyond 3 std: {100 * ((r - r.mean()).abs() > 3 * r.std()).mean():.2f}% "
          f"(Gaussian would give 0.27%) -> heavy tails, which is why MAD is used.")
    print(f"Thresholds from OOF z: positive >= {tp:.2f}, negative <= {tn:.2f} "
          f"(quantiles {a.flag_quantile} / {1 - a.flag_quantile:.2f})")

    print("\n=== 2. FLAG RATES (%): calibration vs test (a big difference means drift) ===")
    rows = {}
    for nm, d in (("OOF", oof), ("test", test)):
        rows[f"{nm} pos"] = 100 * d.groupby("band")["flag_pos"].mean()
        rows[f"{nm} neg"] = 100 * d.groupby("band")["flag_neg"].mean()
    rate = pd.DataFrame(rows)
    rate.index = BAND_NAMES
    rate.loc["ALL"] = [100 * d[c].mean() for d in (oof, test)
                       for c in ("flag_pos", "flag_neg")]
    print(rate.round(2).to_string())

    print("\n=== 3. RAW-DATA QC RATES (%) ===")
    qrows = [{"check": f"PM2.5 identical for >={L}h", "OOF %": 100 * (oof["same_run"] >= L).mean(),
              "test %": 100 * (test["same_run"] >= L).mean()} for L in (4, 6, 12)]
    qrows += [{"check": "PM2.5 > PM10", "OOF %": 100 * oof["qc_pm10"].mean(), "test %": 100 * test["qc_pm10"].mean()},
              {"check": "a pollutant input stale >24h", "OOF %": 100 * oof["qc_stale"].mean(),
               "test %": 100 * test["qc_stale"].mean()}]
    print(pd.DataFrame(qrows).round(2).to_string(index=False))
    for nm, d in (("OOF", oof), ("test", test)):
        fl = d["flag_pos"] | d["flag_neg"]
        print(f"{nm}: any-QC-flag share {100 * d['qc_any'].mean():.2f}% of all hours vs "
              f"{100 * d.loc[fl, 'qc_any'].mean():.2f}% of residual-flagged hours "
              f"(a clear excess would mean flags partly track data problems)")

    gaps = gap_table(raw)
    gaps.to_csv(OUT / "09_qc_gaps.csv", index=False)
    longest_gap = int(gaps["hours"].max()) if not gaps.empty else 0

    print(f"\nRaw PM2.5 outages >= 6h: {len(gaps)} runs, longest {longest_gap} h "
    f"(saved; residual rows cannot see these because outage rows are removed)")

    # ---- episodes
    ep_oof = pd.concat([episodes(oof, s, a.max_gap) for s in ("positive", "negative")], ignore_index=True)
    ep_oof_k = ep_oof[ep_oof["n_flagged_hours"] >= a.min_hours]
    sev_q = {s: {"q50": float(g["severity"].quantile(0.5)), "q90": float(g["severity"].quantile(0.9))}
             for s, g in ep_oof_k.groupby("sign")}
    ep_oof = label(ep_oof, sev_q, a.regional_min)
    ep_test = pd.concat([episodes(test, s, a.max_gap) for s in ("positive", "negative")], ignore_index=True)
    ep_test = label(ep_test, sev_q, a.regional_min)

    print("\n=== 4. EPISODES (merge gap <= {} h; episode needs >= {} flagged hours) ===".format(a.max_gap, a.min_hours))
    for nm, e in (("OOF (calibration)", ep_oof), ("TEST", ep_test)):
        k = e[e["n_flagged_hours"] >= a.min_hours]
        iso = e[e["n_flagged_hours"] < a.min_hours]
        print(f"{nm}: {len(k)} episodes ({(k['sign'] == 'positive').sum()} positive, "
              f"{(k['sign'] == 'negative').sum()} negative); {len(iso)} isolated 1-h flags; "
              f"median duration {k['duration_h'].median():.0f} h, max {k['duration_h'].max():.0f} h")
    print(f"Severity grade cut-offs from OOF episodes (ug/m3*h): {json.dumps({s: {k: round(v, 1) for k, v in d.items()} for s, d in sev_q.items()})}")

    tk = ep_test[ep_test["n_flagged_hours"] >= a.min_hours].copy()
    print("\n=== 5. TEST EPISODES BY HYPOTHESIS LABEL AND GRADE ===")
    print(pd.crosstab(tk["category"], tk["grade"], margins=True).to_string())

    print("\n=== 6. STATION COMPARISON (test) ===")
    hr = test.groupby("station").agg(flag_pos_pct=("flag_pos", "mean"), flag_neg_pct=("flag_neg", "mean"))
    hr = 100 * hr
    pe = tk[tk["sign"] == "positive"].groupby("station").agg(
        pos_episodes=("severity", "size"), pos_severity=("severity", "sum"),
        pos_qc_issue=("category", lambda s: int((s == "possible data-quality / input issue").sum())))
    print(hr.join(pe).fillna(0).round(1).sort_values("pos_severity", ascending=False).to_string())

    print("\n=== 7. TOP 10 POSITIVE EPISODES BY SEVERITY (test) ===")
    cols = ["station", "start", "end", "duration_h", "n_flagged_hours", "peak_abs_resid",
            "peak_actual", "severity", "grade", "max_concurrent", "qc_fraction", "category"]
    print(tk[tk["sign"] == "positive"].sort_values("severity", ascending=False).head(10)[cols].round(1).to_string(index=False))

    print("\n=== 8. TOP 5 NETWORK-WIDE SURGES (>= {} stations flagged positive at the same hour) ===".format(a.regional_min))
    nev = network_events(test, a.regional_min, a.max_gap)
    print(nev.head(5).to_string(index=False) if len(nev) else "none")
    if len(nev):
        nev.to_csv(OUT / "09_network_events_test.csv", index=False)

    w = test[(test["station"] == "Dingling") & test["target_time"].between("2016-07-12", "2016-07-13 23:00")]
    print(f"\nDescriptive: Dingling 12-13 Jul 2016, flagged hours under the new model: "
          f"{int(w['flag_pos'].sum())} positive, {int(w['flag_neg'].sum())} negative of {len(w)}")

    # ---- save
    ep_oof.to_csv(OUT / "09_episodes_oof.csv", index=False)
    ep_test.to_csv(OUT / "09_episodes_test.csv", index=False)
    keep = ["station", "target_time", "y", "pred", "lag0", "resid", "z", "flag_pos", "flag_neg",
            "conc_pos", "same_run", "qc_flat", "qc_pm10", "qc_stale", "age_max"]
    test[keep].to_csv(OUT / "09_test_scored.csv", index=False)
    (OUT / "09_calibration.json").write_text(json.dumps({
        "bands": {"edges_inner": [35, 75, 150], "names": BAND_NAMES,
                  "per_band": {str(b): c for b, c in cal.items()}},
        "thr_positive": tp, "thr_negative": tn, "flag_quantile": a.flag_quantile,
        "max_gap_h": a.max_gap, "min_flagged_hours": a.min_hours, "flat_hours": a.flat_hours,
        "stale_hours": 24, "regional_min_stations": a.regional_min,
        "severity_quantiles": sev_q,
        "calibration_period": [str(oof["target_time"].min()), str(oof["target_time"].max())]},
        indent=2))
    print("\nSaved in outputs/: 09_calibration.json, 09_episodes_oof.csv, 09_episodes_test.csv, "
          "09_test_scored.csv, 09_qc_gaps.csv, 09_network_events_test.csv")


if __name__ == "__main__":
    main()