
import pandas as pd
import os

print("=" * 60)
print("             AEROSENSE AI")
print("        DATA CLEANING AND PREPROCESSING")
print("=" * 60)

# STEP 1: Load combined dataset

data = pd.read_csv(
    "dataset/processed/combined_air_quality.csv"
)

print("\nOriginal dataset shape:", data.shape)

# STEP 2: Create timestamp

data["timestamp"] = pd.to_datetime(
    data[["year", "month", "day", "hour"]]
)

# STEP 3: Sort by station and timestamp

data = data.sort_values(
    ["station", "timestamp"]
).reset_index(drop=True)

print("\nTimestamp created successfully!")

# STEP 4: Remove unnecessary column

data = data.drop(columns=["No"])

# STEP 5: Select prediction target

target = "PM2.5"

print("\nSelected prediction target:", target)

# STEP 6: Check missing values before cleaning

print("\nMissing values before cleaning:")
print(data.isnull().sum())

# STEP 7: Fill missing input features
# Forward fill uses previous available measurements
# within the same monitoring station.

feature_columns = [
    "PM10",
    "SO2",
    "NO2",
    "CO",
    "O3",
    "TEMP",
    "PRES",
    "DEWP",
    "RAIN",
    "wd",
    "WSPM"
]

data[feature_columns] = (
    data.groupby("station")[feature_columns]
    .ffill()
)

# STEP 8: Remove records with missing target values

before = len(data)

data = data.dropna(subset=[target])

removed_target_rows = before - len(data)

print(
    "\nRows removed due to missing PM2.5:",
    removed_target_rows
)

# STEP 9: Remove remaining missing input values

before = len(data)

data = data.dropna()

removed_remaining_rows = before - len(data)

print(
    "Additional rows removed due to missing features:",
    removed_remaining_rows
)

# STEP 10: Check final missing values

print("\nMissing values after cleaning:")
print(data.isnull().sum())

# STEP 11: Check duplicates

print(
    "\nDuplicate records after cleaning:",
    data.duplicated().sum()
)

# STEP 12: Save cleaned dataset

os.makedirs("dataset/processed", exist_ok=True)

data.to_csv(
    "dataset/processed/cleaned_air_quality.csv",
    index=False
)

print("\nFinal cleaned dataset shape:", data.shape)

print("\nNumber of stations:", data["station"].nunique())

print("\nCleaned dataset saved successfully!")

print("\n" + "=" * 60)
print("       PREPROCESSING COMPLETED!")
print("=" * 60)
