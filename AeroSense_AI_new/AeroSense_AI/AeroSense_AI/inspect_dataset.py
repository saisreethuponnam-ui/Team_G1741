import pandas as pd
import glob
import os

print("=" * 60)
print("             AEROSENSE AI")
print("       AIR QUALITY DATASET INSPECTION")
print("=" * 60)

# Step 1: Find all CSV files
files = glob.glob("dataset/raw/*.csv")

if len(files) == 0:
    raise FileNotFoundError(
        "No CSV files found! Check the dataset/raw folder."
    )

print("\nNumber of CSV files found:", len(files))

if len(files) != 12:
    print("WARNING: Expected 12 station CSV files.")

# Step 2: Load individual station datasets
dataframes = []

for file in files:
    df = pd.read_csv(file)

    print("\nStation file:", os.path.basename(file))
    print("Dataset shape:", df.shape)

    dataframes.append(df)

# Step 3: Combine all station datasets
data = pd.concat(dataframes, ignore_index=True)

print("\n" + "=" * 60)
print("             COMBINED DATASET")
print("=" * 60)

# Step 4: Dataset dimensions
print("\nTotal rows and columns:")
print(data.shape)

# Step 5: Column names
print("\nColumn names:")
print(data.columns.tolist())

# Step 6: First five records
print("\nFirst five records:")
print(data.head())

# Step 7: Data types
print("\nData types:")
print(data.dtypes)

# Step 8: Missing values
print("\nMissing values in each column:")
print(data.isnull().sum())

# Step 9: Duplicate records
print("\nTotal duplicate records:")
print(data.duplicated().sum())

# Step 10: Statistical summary
print("\nStatistical summary:")
print(data.describe())

# Step 11: Monitoring stations
print("\nNumber of monitoring stations:")
print(data["station"].nunique())

print("\nStation names:")
print(data["station"].unique())

# Step 12: Save combined dataset
os.makedirs("dataset/processed", exist_ok=True)

data.to_csv(
    "dataset/processed/combined_air_quality.csv",
    index=False
)

print("\nCombined dataset saved successfully!")

print("\n" + "=" * 60)
print("       DATASET INSPECTION COMPLETED!")
print("=" * 60)