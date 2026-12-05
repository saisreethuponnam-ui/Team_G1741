from pathlib import Path
from functools import lru_cache

import pandas as pd


# ============================================
# PROJECT PATHS
# ============================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "AeroSense_AI" / "outputs"

SUPPORTED_HORIZONS = [1, 6, 24]


# ============================================
# LOAD EXPLAINABILITY CSV FILES
# ============================================

@lru_cache(maxsize=9)
def load_explainability_file(file_type: str, horizon: int):

    if horizon not in SUPPORTED_HORIZONS:
        raise ValueError("Horizon must be 1, 6, or 24.")

    allowed_types = {
        "global": "10b_shap_global",
        "local": "10b_shap_local",
        "importance": "10b_importance"
    }

    if file_type not in allowed_types:
        raise ValueError("Invalid explainability file type.")

    file_path = (
        OUTPUT_DIR
        / f"{allowed_types[file_type]}_h{horizon}.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"Explainability output not found: {file_path}"
        )

    return pd.read_csv(file_path)


# ============================================
# GLOBAL SHAP EXPLANATION
# ============================================

def get_global_explanation(horizon: int = 1):

    df = load_explainability_file("global", horizon)

    df = df.sort_values(
        "mean_abs_shap",
        ascending=False
    )

    return {
        "forecast_horizon_hours": horizon,
        "explanation_type": "Global SHAP",
        "description": (
            "Shows which features had the greatest average "
            "influence on model predictions in the test period."
        ),
        "total_features": len(df),
        "features": [
            {
                "feature": row["feature"],
                "mean_absolute_shap": round(
                    float(row["mean_abs_shap"]), 4
                )
            }
            for _, row in df.iterrows()
        ]
    }


# ============================================
# LOCAL SHAP EXPLANATION
# ============================================

def get_local_explanation(
    horizon: int = 1,
    case: str = None,
    station: str = None
):

    df = load_explainability_file("local", horizon)

    if case:
        df = df[df["case"] == case]

    if station:
        df = df[df["station"] == station]

    if df.empty:
        raise ValueError(
            "No matching local SHAP explanation found."
        )

    selected_case = df["case"].iloc[0]
    selected_station = df["station"].iloc[0]
    target_time = df["target_time"].iloc[0]
    df = df[
    (df["case"] == selected_case) &
    (df["station"] == selected_station) &
    (df["target_time"] == target_time)
].copy()

    df = df.sort_values(
        "shap",
        key=lambda values: values.abs(),
        ascending=False
    )

    return {
        "forecast_horizon_hours": horizon,
        "explanation_type": "Local SHAP",
        "case": selected_case,
        "station": selected_station,
        "target_time": str(target_time),
        "description": (
            "Shows how individual input features contributed "
            "to a selected historical test-period prediction. "
            "Positive SHAP values push the prediction higher; "
            "negative values push it lower."
        ),
        "features": [
            {
                "feature": row["feature"],
                "value": round(float(row["value"]), 4),
                "shap_value": round(float(row["shap"]), 4)
            }
            for _, row in df.iterrows()
        ]
    }


# ============================================
# GROUPED FEATURE IMPORTANCE
# ============================================

def get_feature_importance(horizon: int = 1):

    df = load_explainability_file("importance", horizon)

    df = df.sort_values(
        "MAE_increase",
        ascending=False
    )

    return {
        "forecast_horizon_hours": horizon,
        "explanation_type": "Grouped permutation importance",
        "description": (
            "Measures how much test MAE increases when "
            "a group of features is shuffled."
        ),
        "groups": [
            {
                "group": row["group"],
                "mae_increase": round(
                    float(row["MAE_increase"]), 4
                ),
                "increase_percentage": round(
                    float(row["increase_%_of_MAE"]), 2
                ),
                "spread": round(float(row["spread"]), 4)
            }
            for _, row in df.iterrows()
        ]
    }


# ============================================
# AVAILABLE LOCAL EXPLANATION CASES
# ============================================

def get_available_explanation_cases(horizon: int = 1):

    df = load_explainability_file("local", horizon)

    cases = (
        df[["case", "station", "target_time"]]
        .drop_duplicates()
    )

    return {
        "forecast_horizon_hours": horizon,
        "total_cases": len(cases),
        "cases": [
            {
                "case": row["case"],
                "station": row["station"],
                "target_time": str(row["target_time"])
            }
            for _, row in cases.iterrows()
        ]
    }