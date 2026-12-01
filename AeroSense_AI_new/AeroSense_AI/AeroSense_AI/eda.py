import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("=" * 60)
print("              AEROSENSE AI")
print("       EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# STEP 1: Load cleaned dataset

data = pd.read_csv(
    "dataset/processed/cleaned_air_quality.csv"
)

data["timestamp"] = pd.to_datetime(data["timestamp"])

print("\nDataset loaded successfully!")
print("Dataset shape:", data.shape)

# Create output folder

os.makedirs("outputs/eda", exist_ok=True)

sns.set_theme(style="whitegrid")

# STEP 2: PM2.5 distribution

plt.figure(figsize=(10, 6))

sns.histplot(
    data=data,
    x="PM2.5",
    bins=60,
    kde=True
)

plt.title("Distribution of PM2.5 Concentration")
plt.xlabel("PM2.5")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("outputs/eda/pm25_distribution.png")
plt.close()

print("\n1. PM2.5 distribution graph saved.")

# STEP 3: PM2.5 trend over time

daily_pm25 = (
    data.set_index("timestamp")
    .groupby("station")["PM2.5"]
    .resample("D")
    .mean()
    .reset_index()
)

plt.figure(figsize=(14, 6))

sns.lineplot(
    data=daily_pm25,
    x="timestamp",
    y="PM2.5",
    errorbar=None
)

plt.title("Daily Average PM2.5 Trend Across Stations")
plt.xlabel("Date")
plt.ylabel("Average PM2.5")

plt.tight_layout()
plt.savefig("outputs/eda/pm25_trend.png")
plt.close()

print("2. PM2.5 time trend graph saved.")

# STEP 4: Compare pollution across stations

station_pm25 = (
    data.groupby("station")["PM2.5"]
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=station_pm25.values,
    y=station_pm25.index
)

plt.title("Average PM2.5 Across Monitoring Stations")
plt.xlabel("Average PM2.5")
plt.ylabel("Monitoring Station")

plt.tight_layout()
plt.savefig("outputs/eda/station_comparison.png")
plt.close()

print("3. Station comparison graph saved.")

# STEP 5: Correlation heatmap

numeric_data = data.select_dtypes(include="number")

correlation = numeric_data.corr()

plt.figure(figsize=(14, 10))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Between Air Quality and Weather Features")

plt.tight_layout()
plt.savefig("outputs/eda/correlation_heatmap.png")
plt.close()

print("4. Correlation heatmap saved.")

# STEP 6: Hourly pollution patterns

hourly_pm25 = (
    data.groupby("hour")["PM2.5"]
    .mean()
    .reset_index()
)

plt.figure(figsize=(10, 6))

sns.lineplot(
    data=hourly_pm25,
    x="hour",
    y="PM2.5",
    marker="o"
)

plt.title("Average PM2.5 by Hour of the Day")
plt.xlabel("Hour")
plt.ylabel("Average PM2.5")

plt.xticks(range(0, 24))

plt.tight_layout()
plt.savefig("outputs/eda/hourly_pattern.png")
plt.close()

print("5. Hourly pollution graph saved.")

# STEP 7: Monthly pollution patterns

monthly_pm25 = (
    data.groupby("month")["PM2.5"]
    .mean()
    .reset_index()
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=monthly_pm25,
    x="month",
    y="PM2.5"
)

plt.title("Average PM2.5 by Month")
plt.xlabel("Month")
plt.ylabel("Average PM2.5")

plt.tight_layout()
plt.savefig("outputs/eda/monthly_pattern.png")
plt.close()

print("6. Monthly pollution graph saved.")

# STEP 8: Print important statistics

print("\n" + "=" * 60)
print("              EDA SUMMARY")
print("=" * 60)

print("\nPM2.5 Statistics:")
print(data["PM2.5"].describe())

print("\nAverage PM2.5 by station:")
print(station_pm25)

print("\nAverage PM2.5 by month:")
print(monthly_pm25)

print("\nCorrelation with PM2.5:")
print(
    correlation["PM2.5"]
    .sort_values(ascending=False)
)

print("\nAll EDA graphs saved in outputs/eda/")

print("\n" + "=" * 60)
print("       EXPLORATORY DATA ANALYSIS COMPLETED!")
print("=" * 60)