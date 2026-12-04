
from pathlib import Path
from functools import lru_cache
import importlib.util

import joblib
import numpy as np
import pandas as pd


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ML_ROOT = PROJECT_ROOT / "AeroSense_AI"

MODEL_DIR = ML_ROOT / "models"

DATASET_PATH = (
    ML_ROOT
    / "dataset"
    / "processed"
    / "combined_air_quality.csv"
)

FEATURES_PATH = (
    ML_ROOT
    / "aerosense"
    / "features.py"
)


# ==================================================
# 2. SUPPORTED FORECAST HORIZONS
# ==================================================

SUPPORTED_HORIZONS = [1, 6, 24]


# ==================================================
# 3. LOAD FEATURE ENGINEERING MODULE
# ==================================================

@lru_cache(maxsize=1)
def load_feature_module():

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Feature module not found: {FEATURES_PATH}"
        )

    spec = importlib.util.spec_from_file_location(
        "aerosense_features",
        FEATURES_PATH
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            "Unable to load feature engineering module."
        )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


# ==================================================
# 4. LOAD TRAINED FORECAST MODEL
# ==================================================

@lru_cache(maxsize=3)
def load_forecast_model(horizon):

    if horizon not in SUPPORTED_HORIZONS:
        raise ValueError(
            f"Unsupported horizon: {horizon}. "
            f"Choose one of {SUPPORTED_HORIZONS}."
        )

    model_path = (
        MODEL_DIR
        / f"aerosense_h{horizon}.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Forecast model not found: {model_path}"
        )

    bundle = joblib.load(model_path)

    required_keys = [
        "model",
        "horizon",
        "features",
        "stations",
        "fill_limit"
    ]

    missing_keys = [
        key for key in required_keys
        if key not in bundle
    ]

    if missing_keys:
        raise ValueError(
            f"Model bundle is missing keys: {missing_keys}"
        )

    if bundle["horizon"] != horizon:
        raise ValueError(
            "Model horizon does not match requested horizon."
        )

    return bundle


# ==================================================
# 5. LOAD RAW DATASET
# ==================================================

@lru_cache(maxsize=1)
def load_raw_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    feature_module = load_feature_module()

    return feature_module.load_raw(DATASET_PATH)


# ==================================================
# 6. BUILD FORECAST FEATURES
# ==================================================

@lru_cache(maxsize=3)
def prepare_forecast_data(horizon):

    if horizon not in SUPPORTED_HORIZONS:
        raise ValueError(
            f"Unsupported horizon: {horizon}"
        )

    bundle = load_forecast_model(horizon)

    raw = load_raw_dataset()

    feature_module = load_feature_module()

    # Use the same feature engineering used during training
    features = feature_module.build_features(
        raw,
        fill_limit=bundle["fill_limit"]
    )

    features = features.copy()

    # Station encoding
    station_mapping = {
        station: index
        for index, station in enumerate(bundle["stations"])
    }

    features["station_code"] = (
        features["station"].map(station_mapping)
    )

    # Calculate future target time
    target_time = (
        features["origin"]
        + pd.Timedelta(hours=horizon)
    )

    # Time-based features
    features["hour_sin"] = np.sin(
        2 * np.pi * target_time.dt.hour / 24
    )

    features["hour_cos"] = np.cos(
        2 * np.pi * target_time.dt.hour / 24
    )

    features["month_sin"] = np.sin(
        2 * np.pi * target_time.dt.month / 12
    )

    features["month_cos"] = np.cos(
        2 * np.pi * target_time.dt.month / 12
    )

    features["target_time"] = target_time

    return features


# ==================================================
# 7. GENERATE FORECAST FOR ONE STATION
# ==================================================

def forecast_station(station_name, horizon):

    if horizon not in SUPPORTED_HORIZONS:
        raise ValueError(
            f"Unsupported horizon: {horizon}. "
            f"Choose 1, 6, or 24."
        )

    bundle = load_forecast_model(horizon)

    features = prepare_forecast_data(horizon)

    # Check station availability
    station_data = features[
        features["station"] == station_name
    ].copy()

    if station_data.empty:
        raise ValueError(
            f"Station not found: {station_name}"
        )

    station_data = station_data.sort_values(
        "origin"
    )

    latest_station_timestamp = station_data["origin"].max()

    feature_names = bundle["features"]

    # Verify that all model features exist
    missing_features = [
        name for name in feature_names
        if name not in station_data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    # Select only rows with complete model inputs
    valid_data = station_data.dropna(
        subset=feature_names
    )

    if valid_data.empty:
        raise ValueError(
            f"No valid forecast input available "
            f"for station: {station_name}"
        )

    # Latest valid historical feature row
    latest = valid_data.iloc[-1]

    # Measure how old the selected input is compared with
    # the latest observation available for this station.
    input_gap_hours = (
        latest_station_timestamp - latest["origin"]
    ).total_seconds() / 3600

    forecast_status = (
        "latest_available" if input_gap_hours == 0
        else "stale_inputs"
    )

    # Prepare model input in the exact training feature order
    input_data = pd.DataFrame(
        [latest[feature_names].to_dict()],
        columns=feature_names
    )

    # Final validation
    if input_data.isnull().any().any():
        missing_values = input_data.columns[
            input_data.isnull().any()
        ].tolist()

        raise ValueError(
            f"Forecast input contains missing values: "
            f"{missing_values}"
        )

    # Generate prediction
    prediction = float(
        bundle["model"].predict(input_data)[0]
    )

    # Return forecast result
    return {
        "station": station_name,
        "forecast_horizon_hours": horizon,
        "forecast_origin": latest["origin"].isoformat(),
        "target_time": latest["target_time"].isoformat(),
        "latest_station_timestamp": latest_station_timestamp.isoformat(),
        "input_gap_hours": round(input_gap_hours, 1),
        "forecast_status": forecast_status,
        "forecast_pm25": round(prediction, 2),
        "pollutant": "PM2.5",
        "unit": "µg/m³",
        "model_name": f"AeroSense H{horizon}",
        "model_type": type(
            bundle["model"]
        ).__name__,
        "dataset": "Beijing Multi-Site Air Quality",
        "dataset_location": "Beijing, China"
    }


# ==================================================
# 8. CLEAR FORECAST CACHE
# ==================================================

def clear_forecast_cache():

    prepare_forecast_data.cache_clear()

    load_raw_dataset.cache_clear()

    load_forecast_model.cache_clear()

    load_feature_module.cache_clear()
