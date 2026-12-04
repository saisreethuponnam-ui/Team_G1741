
from sqlalchemy import text
from backend.database.connection import engine

with engine.connect() as connection:

    print("\n1. TOTAL DATABASE RECORDS\n")

    total = connection.execute(text("""
        SELECT COUNT(*)
        FROM air_quality_records
    """)).scalar()

    print("Total records:", total)

    print("\n2. STATION-WISE RECORD COUNTS\n")

    results = connection.execute(text("""
        SELECT
            s.station_name,
            COUNT(a.id) AS total_records,
            MIN(a.observed_at) AS first_reading,
            MAX(a.observed_at) AS last_reading
        FROM stations s
        LEFT JOIN air_quality_records a
            ON s.id = a.station_id
        GROUP BY s.id, s.station_name
        ORDER BY s.id
    """))

    for row in results:
        print(
            row.station_name,
            "| Records:", row.total_records,
            "| First:", row.first_reading,
            "| Last:", row.last_reading
        )

    print("\n3. MISSING PM2.5 VALUES\n")

    missing = connection.execute(text("""
        SELECT COUNT(*)
        FROM air_quality_records
        WHERE pm25 IS NULL
    """)).scalar()

    print("Missing PM2.5 readings:", missing)

    print("\n4. SAMPLE DATABASE RECORDS\n")

    samples = connection.execute(text("""
        SELECT
            s.station_name,
            a.observed_at,
            a.pm25,
            a.pm10,
            a.temperature
        FROM air_quality_records a
        JOIN stations s ON a.station_id = s.id
        ORDER BY a.id
        LIMIT 5
    """))

    for row in samples:
        print(row)

    print("\nVERIFICATION COMPLETED")
