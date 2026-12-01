"""
Shared feature builder for AeroSense AI (used by training now, by the API later).

Convention
----------
A row describes a FORECAST ORIGIN o: the latest hour whose readings are known.
Features use readings at o, o-1, ... only. The target for horizon h is PM2.5 at o+h.

Mapping to the original pipeline (horizon 1, where the target hour is t = o+1):
    PM2.5_lag_1 -> pm25_lag0      PM2.5_lag_3 -> pm25_lag2
    PM2.5_lag_6 -> pm25_lag5      PM2.5_lag_24 -> pm25_lag23
    PM2.5_rolling_k -> pm25_rollk (mean of the k readings o-k+1 .. o)
    X_lag_1 (other columns) -> x   (value at o)
Calendar features (hour, month) refer to the TARGET time o+h, which is known in advance.
"""
import numpy as np
import pandas as pd

PM = "PM2.5"
POLL = ["PM10", "SO2", "NO2", "CO", "O3"]
WEATHER = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
PM_LAGS = (0, 2, 5, 23)
PM_WINDOWS = (3, 6, 24)
HORIZONS = [1, 6, 24]
WD_FILL_LIMIT = 6

COMPASS = {
    "N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5, "E": 90.0, "ESE": 112.5,
    "SE": 135.0, "SSE": 157.5, "S": 180.0, "SSW": 202.5, "SW": 225.0,
    "WSW": 247.5, "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5,
}


def load_raw(path):
    """Load the combined raw file, sorted, and verify a complete hourly grid per station
    (otherwise shift-based lags and targets would not be exactly h hours apart)."""
    raw = pd.read_csv(path)
    raw["timestamp"] = pd.to_datetime(raw[["year", "month", "day", "hour"]])
    raw = raw.sort_values(["station", "timestamp"]).reset_index(drop=True)
    steps = raw.groupby("station")["timestamp"].diff().dropna()
    if not (steps == pd.Timedelta(hours=1)).all():
        raise ValueError("Raw timestamps are not a complete hourly grid per station.")
    return raw


def build_features(raw, fill_limit=None):
    """Horizon-independent features at each origin.

    fill_limit=None reproduces the original unlimited forward-fill of pollutants.
    fill_limit=N keeps a stale value for at most N hours, then leaves NaN.
    age_<pollutant> = hours since that pollutant was last REALLY observed (0 = observed at o).
    """
    g = raw.groupby("station")
    cols = {"station": raw["station"], "origin": raw["timestamp"]}

    for k in PM_LAGS:
        cols[f"pm25_lag{k}"] = g[PM].shift(k)
    for w in PM_WINDOWS:
        cols[f"pm25_roll{w}"] = g[PM].transform(
            lambda x, w=w: x.rolling(w, min_periods=w).mean())

    for c in POLL:
        key = c.lower()
        cols[key] = g[c].ffill(limit=fill_limit)
        last_seen = raw["timestamp"].where(raw[c].notna()).groupby(raw["station"]).ffill()
        cols[f"age_{key}"] = (raw["timestamp"] - last_seen).dt.total_seconds() / 3600

    for c in WEATHER:
        cols[c.lower()] = g[c].ffill()

    deg = g["wd"].ffill(limit=WD_FILL_LIMIT).map(COMPASS)
    cols["wd_sin"] = np.sin(np.radians(deg))
    cols["wd_cos"] = np.cos(np.radians(deg))

    # mean PM2.5 over all stations reporting at the origin hour (known at forecast time)
    cols["pm25_region"] = raw.groupby("timestamp")[PM].transform("mean")
    return pd.DataFrame(cols)


def horizon_frame(feat, h):
    """Attach the h-hour-ahead target and calendar features of the TARGET time.
    Keeps only origins with 24 consecutive PM2.5 readings and an observed target."""
    d = feat.copy()
    d["horizon"] = h
    d["target_time"] = d["origin"] + pd.Timedelta(hours=h)
    d["y"] = d.groupby("station")["pm25_lag0"].shift(-h)
    hr = d["target_time"].dt.hour
    mon = d["target_time"].dt.month
    d["hour_sin"] = np.sin(2 * np.pi * hr / 24)
    d["hour_cos"] = np.cos(2 * np.pi * hr / 24)
    d["month_sin"] = np.sin(2 * np.pi * mon / 12)
    d["month_cos"] = np.cos(2 * np.pi * mon / 12)
    d = d[d["pm25_roll24"].notna() & d["y"].notna()]
    return d.reset_index(drop=True)


def test_cutoff(h1_frame):
    """Same rule as train_model.py: 80th percentile of unique target timestamps."""
    u = np.sort(h1_frame["target_time"].unique())
    return pd.Timestamp(u[int(len(u) * 0.80)])


def validation_folds(cutoff, n_folds=4, block_days=120):
    """Expanding-window folds inside the training period, oldest first.
    Each fold: (val_start, val_end); training = target_time < val_start."""
    folds = []
    for k in range(n_folds, 0, -1):
        end = cutoff - pd.Timedelta(days=block_days * (k - 1))
        folds.append((end - pd.Timedelta(days=block_days), end))
    return folds


def split_fold(d, val_start, val_end):
    """Split by TARGET time, so all stations at a timestamp share one side and no
    training label lies at or after the validation start."""
    train = d[d["target_time"] < val_start]
    val = d[(d["target_time"] >= val_start) & (d["target_time"] < val_end)]
    return train, val