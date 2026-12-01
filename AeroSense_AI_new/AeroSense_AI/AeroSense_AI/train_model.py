import pandas as pd
import numpy as np
import os
import joblib
import time

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("=" * 65)
print("                  AEROSENSE AI")
print("             MACHINE LEARNING TRAINING")
print("=" * 65)

# STEP 1: LOAD DATASET

data = pd.read_csv(
    "dataset/processed/feature_engineered.csv"
)

data["timestamp"] = pd.to_datetime(data["timestamp"])
data = data.sort_values("timestamp").reset_index(drop=True)

print("\nDataset loaded:", data.shape)

# STEP 2: SELECT FEATURES

numeric_features = [
    "PM2.5_lag_1",
    "PM2.5_lag_3",
    "PM2.5_lag_6",
    "PM2.5_lag_24",

    "PM10_lag_1",
    "CO_lag_1",
    "NO2_lag_1",
    "SO2_lag_1",
    "O3_lag_1",

    "TEMP_lag_1",
    "PRES_lag_1",
    "DEWP_lag_1",
    "RAIN_lag_1",
    "WSPM_lag_1",

    "PM2.5_rolling_3",
    "PM2.5_rolling_6",
    "PM2.5_rolling_24",

    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos"
]

categorical_features = ["station"]

target = "PM2.5"

X = data[numeric_features + categorical_features]
y = data[target]

# STEP 3: CHRONOLOGICAL TRAIN-TEST SPLIT

unique_times = np.sort(data["timestamp"].unique())

split_index = int(len(unique_times) * 0.80)
split_time = unique_times[split_index]

train_mask = data["timestamp"] < split_time
test_mask = data["timestamp"] >= split_time

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))
print("Training cutoff:", split_time)

# STEP 4: PREPROCESSING

preprocessor = ColumnTransformer(
    transformers=[
        (
            "station",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_features
        )
    ],
    remainder="passthrough"
)

# STEP 5: DEFINE MODELS

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=18,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "HistGradientBoosting": HistGradientBoostingRegressor(
        max_iter=120,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=42
    )
}

results = []
trained_models = {}

# STEP 6: TRAIN AND EVALUATE

for name, model in models.items():

    print("\n" + "-" * 55)
    print("Training:", name)

    start_time = time.time()

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    duration = time.time() - start_time

    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("R2 Score:", round(r2, 4))
    print("Training time:", round(duration, 2), "seconds")

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2,
        "Training Time": duration
    })

    trained_models[name] = pipeline

# STEP 7: COMPARE MODELS

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="RMSE"
).reset_index(drop=True)

print("\n" + "=" * 65)
print("                 MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

# STEP 8: SELECT BEST MODEL

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print("\nBest model:", best_model_name)

# STEP 9: SAVE MODEL AND RESULTS

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

joblib.dump(
    best_model,
    "models/best_model.pkl"
)

results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

joblib.dump(
    numeric_features + categorical_features,
    "models/feature_names.pkl"
)

print("\nBest model saved successfully!")
print("Location: models/best_model.pkl")

print("Comparison saved successfully!")
print("Location: outputs/model_comparison.csv")

print("\n" + "=" * 65)
print("           MODEL TRAINING COMPLETED!")
print("=" * 65)