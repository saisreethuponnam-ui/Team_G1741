"""
Stage 10A (read-only except new outputs): prediction intervals, calibration, peak bias.

Interval calibration uses ONLY Stage 7 out-of-fold (training-period) residuals, per level
band of the last observed PM2.5. Test predictions (Stage 8) are used only to CHECK the
frozen calibration. Nothing is tuned on the test period.

Writes NEW files: outputs/10_intervals.json, outputs/10_interval_test_coverage.csv
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from aerosense import evaluation as E

OUT = ROOT / "outputs"
HORIZONS = [1, 6, 24]
EDGES = [-np.inf, 35, 75, 150, np.inf]
BAND_NAMES = ["<35", "35-75", "75-150", ">=150"]
ALPHA = 0.10                                   # 90% interval, fixed in advance
LNY = [pd.Timestamp("2015-02-19"), pd.Timestamp("2016-02-08"), pd.Timestamp("2017-01-28")]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def band_of(x):
    return pd.cut(pd.Series(np.asarray(x)), EDGES, labels=range(4), right=False).astype(int).to_numpy()


def coverage(covered, blocks, n_boot=1000):
    r, lo, hi = E._ratio_with_ci(covered.astype(float), np.ones(len(covered)), blocks, n_boot)
    return 100 * r, 100 * lo, 100 * hi


def section0_new_year():
    print("=== 0. NETWORK-WIDE POSITIVE EPISODES IN THE OOF PERIOD (>= 6 stations, >= 2 flagged hours) ===")
    ep = pd.read_csv(OUT / "09_episodes_oof.csv", parse_dates=["start", "end"])
    e = ep[(ep["sign"] == "positive") & (ep["n_flagged_hours"] >= 2) & (ep["max_concurrent"] >= 6)].copy()
    if e.empty:
        print("none")
        return
    e["date"] = e["start"].dt.date
    t = e.groupby("date").agg(stations=("station", "nunique"), max_concurrent=("max_concurrent", "max"),
                              peak_actual=("peak_actual", "max"),
                              total_severity=("severity", "sum")).sort_values("max_concurrent", ascending=False)
    print(t.head(10).round(0).to_string())
    print("\nHypothesis check: episodes starting within +-1 day of Lunar New Year's Day (OOF dates only)")
    for d in LNY[:2]:
        w = e[(e["start"] >= d - pd.Timedelta(days=1)) & (e["start"] < d + pd.Timedelta(days=2))]
        print(f"  {d.date()}: {w['station'].nunique()} stations, "
              f"max concurrent {int(w['max_concurrent'].max()) if len(w) else 0}, "
              f"peak actual {w['peak_actual'].max() if len(w) else float('nan')}")
    print(f"  (the 2017-01-28 test event is the third New Year's Day; the OOF dates are the out-of-sample check)")
    print(f"Number of distinct dates with a network-wide positive episode in OOF: {e['date'].nunique()}")


def main():
    section0_new_year()
    cfg, cov_rows = {}, []
    for h in HORIZONS:
        print(f"\n################ HORIZON {h} h ################")
        oof = pd.read_csv(OUT / f"07_oof_predictions_h{h}.csv", parse_dates=["origin", "target_time"])
        te = pd.read_csv(OUT / f"08_test_predictions_h{h}.csv", parse_dates=["origin", "target_time"])
        oof["lag0"] = oof["persist"]
        te["lag0"] = te["pm25_lag0"]
        oof["resid"] = oof["y"] - oof["pred"]
        te["resid"] = te["y"] - te["pred"]
        oof["band"], te["band"] = band_of(oof["lag0"]), band_of(te["lag0"])

        # ---- calibrate on OOF only
        qs = {}
        for b in range(4):
            r = oof.loc[oof["band"] == b, "resid"]
            qs[b] = (float(r.quantile(ALPHA / 2)), float(r.quantile(1 - ALPHA / 2)))
        cfg[str(h)] = {BAND_NAMES[b]: {"q_low": qs[b][0], "q_high": qs[b][1]} for b in range(4)}
        for d in (oof, te):
            d["lo"] = np.maximum(d["pred"] + d["band"].map({b: qs[b][0] for b in qs}), 0)
            d["hi"] = d["pred"] + d["band"].map({b: qs[b][1] for b in qs})
            d["cov"] = (d["y"] >= d["lo"]) & (d["y"] <= d["hi"])
            d["width"] = d["hi"] - d["lo"]

        print(f"Target coverage {100 * (1 - ALPHA):.0f}%. Residual quantiles per band (q05, q95):")
        print(pd.DataFrame({BAND_NAMES[b]: [round(qs[b][0], 1), round(qs[b][1], 1)] for b in qs},
                           index=["q05", "q95"]).to_string())
        print(f"OOF coverage (sanity, same data as calibration): {100 * oof['cov'].mean():.1f}%")

        blocks = E.block_ids(te["target_time"].to_numpy())
        c, lo, hi = coverage(te["cov"].to_numpy(), blocks)
        print(f"\nTEST coverage: {c:.1f}%  95% block-bootstrap CI [{lo:.1f}, {hi:.1f}] | "
              f"mean width {te['width'].mean():.1f} ug/m3")
        cov_rows.append({"horizon": h, "group": "ALL", "n": len(te), "coverage_%": c,
                         "ci_lo": lo, "ci_hi": hi, "mean_width": te["width"].mean()})

        print("\nTest coverage by level of the last reading (ex-ante):")
        rows = []
        for b in range(4):
            m = (te["band"] == b).to_numpy()
            c, lo, hi = coverage(te.loc[m, "cov"].to_numpy(), blocks[m], 500)
            rows.append({"band": BAND_NAMES[b], "n": int(m.sum()), "coverage_%": c, "ci": f"[{lo:.1f},{hi:.1f}]",
                         "mean_width": te.loc[m, "width"].mean()})
            cov_rows.append({"horizon": h, "group": f"band {BAND_NAMES[b]}", "n": int(m.sum()),
                             "coverage_%": c, "ci_lo": lo, "ci_hi": hi, "mean_width": te.loc[m, "width"].mean()})
        print(pd.DataFrame(rows).round(1).to_string(index=False))

        st = te.groupby("station").agg(n=("cov", "size"), coverage=("cov", "mean"), width=("width", "mean"))
        st["coverage"] *= 100
        print(f"\nTest coverage by station: min {st['coverage'].min():.1f}% ({st['coverage'].idxmin()}), "
              f"max {st['coverage'].max():.1f}% ({st['coverage'].idxmax()})")
        te["month"] = te["target_time"].dt.to_period("M").astype(str)
        mo = te.groupby("month")["cov"].mean() * 100
        print("Test coverage by month (%):", {k: round(v, 1) for k, v in mo.items()})
        stale = te["age_max"] > 24
        print(f"Stale-input rows (age_max > 24 h): n={int(stale.sum())}, coverage {100 * te.loc[stale, 'cov'].mean():.1f}%")

        # ---- calibration by PREDICTED level (valid conditioning)
        pe = [-np.inf, 35, 75, 150, 250, np.inf]
        pn = ["pred <35", "35-75", "75-150", "150-250", ">=250"]
        te["pbin"] = pd.cut(te["pred"], pe, labels=pn, right=False)
        t1 = te.groupby("pbin", observed=True).agg(n=("y", "size"), mean_pred=("pred", "mean"),
                                                   mean_actual=("y", "mean"), mean_persist=("lag0", "mean"))
        t1["bias(actual-pred)"] = t1["mean_actual"] - t1["mean_pred"]
        print("\nCALIBRATION grouped by PREDICTED value (valid view; positive bias = under-prediction):")
        print(t1.round(1).to_string())

        # ---- outcome-defined (descriptive only)
        ae = [-np.inf, 35, 75, 150, 250, np.inf]
        te["abin"] = pd.cut(te["y"], ae, labels=["actual <35", "35-75", "75-150", "150-250", ">=250"], right=False)
        t2 = te.groupby("abin", observed=True).agg(n=("y", "size"), mean_actual=("y", "mean"),
                                                   mean_pred=("pred", "mean"), mean_persist=("lag0", "mean"))
        t2["model_bias"] = t2["mean_actual"] - t2["mean_pred"]
        t2["persist_bias"] = t2["mean_actual"] - t2["mean_persist"]
        print("\nDESCRIPTIVE ONLY (rows grouped by the realised outcome, so regression to the mean is expected):")
        print(t2.round(1).to_string())

    (OUT / "10_intervals.json").write_text(json.dumps(
        {"alpha": ALPHA, "bands": BAND_NAMES, "edges_inner": [35, 75, 150],
         "calibration": "Stage 7 out-of-fold residual quantiles per level band of the last reading",
         "horizons": cfg}, indent=2))
    pd.DataFrame(cov_rows).to_csv(OUT / "10_interval_test_coverage.csv", index=False)
    print("\nSaved: outputs/10_intervals.json, outputs/10_interval_test_coverage.csv")


if __name__ == "__main__":
    main()