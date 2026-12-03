
from pathlib import Path
from datetime import datetime
import csv

from sqlalchemy import text
from backend.database.connection import engine

# Original dataset folder
# Original dataset folder
# Dataset folder
# Dataset folder
PROJECT_ROOT = Path(__file__).resolve().parent
RAW_FOLDER = PROJECT_ROOT / "AeroSense_AI" / "dataset" / "raw"

# Number of records inserted per batch




# Number of records inserted per batch
BATCH_SIZE = 1000

# Convert missing values into SQL NULL
MISSING_VALUES = {"", "NA", "N/A", "NaN", "NULL", "null", "\\N"}

# Map CSV columns to MySQL columns
COLUMN_MAPPING = {
    "PM2.5": "pm25",
    "PM10": "pm10",
    "SO2": "so2",
    "NO2": "no2",
    "CO": "co",
    "O3": "o3",
    "TEMP": "temperature",
    "PRES": "pressure",
    "DEWP": "dew_point",
    "RAIN": "rainfall",
    "WSPM": "wind_speed"
}

INSERT_SQL = text("""
    INSERT INTO air_quality_records (
        station_id,
        observed_at,
        pm25,
        pm10,
        so2,
        no2,
        co,
        o3,
        temperature,
        pressure,
        dew_point,
        rainfall,
        wind_speed
    )
    VALUES (
        :station_id,
        :observed_at,
        :pm25,
        :pm10,
        :so2,
        :no2,
        :co,
        :o3,
        :temperature,
        :pressure,
        :dew_point,
        :rainfall,
        :wind_speed
    )
    ON DUPLICATE KEY UPDATE id = id
""")


def convert_value(value):
    value = (value or "").strip()

    if value in MISSING_VALUES:
        return None

    return float(value)


def main():

    print("\nAEROSENSE AI - AIR QUALITY DATA IMPORT\n")

    files = sorted(RAW_FOLDER.glob("PRSA_Data_*.csv"))

    if len(files) != 12:
        raise RuntimeError(
            f"Expected 12 station CSV files, found {len(files)}."
        )

    # Load station names and IDs from MySQL
    with engine.connect() as connection:
        rows = connection.execute(text("""
            SELECT id, station_name
            FROM stations
        """))

        station_ids = {
            row.station_name: row.id for row in rows
        }

        initial_count = connection.execute(text(
            "SELECT COUNT(*) FROM air_quality_records"
        )).scalar()

    print("Stations registered:", len(station_ids))
    print("Records already in database:", initial_count)

    if len(station_ids) != 12:
        raise RuntimeError("Expected 12 stations in MySQL.")

    total_processed = 0
    total_batches = 0

    for file in files:

        print(f"\nProcessing: {file.name}")

        batch = []
        file_count = 0

        with file.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as csv_file:

            reader = csv.DictReader(csv_file)

            for row in reader:

                station_name = row["station"].strip()

                if station_name not in station_ids:
                    raise ValueError(
                        f"Unknown station: {station_name}"
                    )

                station_id = station_ids[station_name]

                observed_at = datetime(
                    int(row["year"]),
                    int(row["month"]),
                    int(row["day"]),
                    int(row["hour"])
                )

                record = {
                    "station_id": station_id,
                    "observed_at": observed_at
                }

                for csv_column, db_column in COLUMN_MAPPING.items():
                    record[db_column] = convert_value(
                        row[csv_column]
                    )

                batch.append(record)
                file_count += 1

                if len(batch) >= BATCH_SIZE:

                    with engine.begin() as connection:
                        connection.execute(INSERT_SQL, batch)

                    total_batches += 1
                    batch.clear()

        # Insert remaining records
        if batch:
            with engine.begin() as connection:
                connection.execute(INSERT_SQL, batch)

            total_batches += 1

        total_processed += file_count

        print("Station:", station_name)
        print("CSV records processed:", file_count)

    # Verify final database count
    with engine.connect() as connection:
        final_count = connection.execute(text(
            "SELECT COUNT(*) FROM air_quality_records"
        )).scalar()

    print("\n--------------------------------")
    print("IMPORT PROCESS COMPLETED")
    print("--------------------------------")
    print("CSV records processed:", total_processed)
    print("Batches processed:", total_batches)
    print("Records in database:", final_count)
    print("New records added:", final_count - initial_count)


if __name__ == "__main__":
    main()
