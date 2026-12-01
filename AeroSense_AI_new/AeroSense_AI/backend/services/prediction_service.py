
from pathlib import Path
from functools import lru_cache

import joblib
import pandas as pd


# ============================================
# PROJECT PATHS
# ============================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "AeroSense_AI"
    / "models"
    / "best_model.pkl"
)

DATASET_PATH = (
    PROJECT_ROOT
    / "AeroSense_AI"
    / "dataset"
    / "processed"
    / "feature_engineered.csv"
)


# ============================================
# LOAD TRAINED MODEL
# ============================================

@lru_cache(maxsize=1)
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


# ============================================
# LOAD PROCESSED DATASET
# ============================================

@lru_cache(maxsize=1)
def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    return df


# ============================================
# MODEL FEATURES
# ============================================

def get_model_features():

    model = load_model()

    return list(model.feature_names_in_)


# ============================================
# PREPARE STATION DATA
# ============================================

def prepare_station_data(station_name: str):

    df = load_dataset()

    if "station" not in df.columns:
        raise ValueError(
            "Dataset does not contain station column"
        )

    if "PM2.5" not in df.columns:
        raise ValueError(
            "Dataset does not contain PM2.5 column"
        )

    station_data = df[
        df["station"] == station_name
    ].copy()

    if station_data.empty:
        raise ValueError(
            f"Station not found: {station_name}"
        )

    feature_names = get_model_features()

    missing_features = [
        feature
        for feature in feature_names
        if feature not in station_data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    station_data = station_data.dropna(
        subset=["timestamp", "PM2.5"] + feature_names
    )

    station_data = station_data.sort_values(
        "timestamp"
    )

    if station_data.empty:
        raise ValueError(
            f"No valid prediction records for {station_name}"
        )

    return station_data, feature_names


# ============================================
# PREDICT LATEST STATION RECORD
# ============================================

def predict_station(station_name: str):

    model = load_model()

    station_data, feature_names = prepare_station_data(
        station_name
    )

    latest_record = station_data.iloc[-1]

    input_data = pd.DataFrame(
        [latest_record[feature_names].to_dict()],
        columns=feature_names
    )

    predicted_pm25 = float(
        model.predict(input_data)[0]
    )

    actual_pm25 = float(latest_record["PM2.5"])

    return {
        "station": station_name,

        "timestamp": latest_record[
            "timestamp"
        ].isoformat(),

        "actual_pm25": round(actual_pm25, 2),

        "predicted_pm25": round(
            predicted_pm25, 2
        ),

        "absolute_error": round(
            abs(actual_pm25 - predicted_pm25), 2
        )
    }


# ============================================
# PREDICT MULTIPLE HISTORICAL RECORDS
# ============================================

def predict_station_history(
    station_name: str,
    limit: int = 30
):

    model = load_model()

    station_data, feature_names = prepare_station_data(
        station_name
    )

    # Select the most recent valid records
    history = station_data.tail(limit).copy()

    # Prepare all model inputs
    input_data = history[feature_names].copy()

    # Generate predictions
    predictions = model.predict(input_data)

    records = []

    for (_, row), prediction in zip(
        history.iterrows(),
        predictions
    ):

        actual_pm25 = float(row["PM2.5"])
        predicted_pm25 = float(prediction)

        records.append({

            "station": station_name,

            "timestamp": row[
                "timestamp"
            ].isoformat(),

            "actual_pm25": round(
                actual_pm25, 2
            ),

            "predicted_pm25": round(
                predicted_pm25, 2
            ),

            "absolute_error": round(
                abs(actual_pm25 - predicted_pm25), 2
            )

        })

    return {

        "station": station_name,

        "total_records": len(records),

        "records": records

    }


# ============================================
# GET AVAILABLE MONITORING STATIONS
# ============================================

def get_stations():

    df = load_dataset()

    return sorted(
        df["station"].dropna().unique().tolist()
    )
