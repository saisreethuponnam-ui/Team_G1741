
from sqlalchemy.orm import Session

from backend.database.models import (
    Station,
    PredictionEvaluation
)

from backend.services.prediction_service import (
    predict_station,
    get_stations
)


def save_all_evaluations(db: Session):
    saved_count = 0
    skipped_count = 0
    results = []

    for station_name in get_stations():

        # Get historical prediction and actual PM2.5
        result = predict_station(station_name)

        # Find or create station
        station = db.query(Station).filter(
            Station.station_name == station_name
        ).first()

        if station is None:
            station = Station(
                station_name=station_name,
                city="Beijing",
                country="China"
            )
            db.add(station)
            db.flush()

        # Check for an existing evaluation
        existing = db.query(PredictionEvaluation).filter(
            PredictionEvaluation.station_id == station.id,
            PredictionEvaluation.observed_at == result["timestamp"],
            PredictionEvaluation.model_name == "Random Forest"
        ).first()

        if existing:
            skipped_count += 1
            results.append({
                "station": station_name,
                "status": "Already saved"
            })
            continue

        evaluation = PredictionEvaluation(
            station_id=station.id,
            observed_at=result["timestamp"],
            actual_pm25=result["actual_pm25"],
            predicted_pm25=result["predicted_pm25"],
            absolute_error=result["absolute_error"],
            model_name="Random Forest"
        )

        db.add(evaluation)
        saved_count += 1

        results.append({
            "station": station_name,
            "status": "Saved",
            "actual_pm25": result["actual_pm25"],
            "predicted_pm25": result["predicted_pm25"],
            "absolute_error": result["absolute_error"]
        })

    db.commit()

    return {
        "total_stations": len(results),
        "saved_count": saved_count,
        "skipped_count": skipped_count,
        "results": results
    }
