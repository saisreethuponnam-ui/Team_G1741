from backend.database.connection import engine
from sqlalchemy import text

with engine.connect() as connection:
    print("TOTAL RECORDS:")
    print(connection.execute(
        text("SELECT COUNT(*) FROM air_quality_records")
    ).scalar())

    print("\nRECORDS PER STATION:")
    rows = connection.execute(text("""
        SELECT s.station_name, COUNT(a.id) AS total_records
        FROM stations s
        LEFT JOIN air_quality_records a ON s.id = a.station_id
        GROUP BY s.id, s.station_name
        ORDER BY s.station_name
    """))

    for row in rows:
        print(row.station_name, ":", row.total_records)

    print("\nDATE RANGE:")
    row = connection.execute(text("""
        SELECT MIN(observed_at), MAX(observed_at)
        FROM air_quality_records
    """)).fetchone()

    print("Earliest:", row[0])
    print("Latest:", row[1])
