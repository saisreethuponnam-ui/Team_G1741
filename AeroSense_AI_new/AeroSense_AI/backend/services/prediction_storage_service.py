
from datetime import datetime

from backend.database.connection import SessionLocal
from backend.database.models import Station, Prediction


def save_forecast_prediction(forecast_result):
    """Save or update a forecast prediction in MySQL."""

    db = SessionLocal()

    try:
        station_name = forecast_result["station"]

        station = (
            db.query(Station)
            .filter(Station.station_name == station_name)
            .first()
        )

        if station is None:
            raise ValueError(
                f"Station not found: {station_name}"
            )

        target_time = datetime.fromisoformat(
            forecast_result["target_time"]
        )

        horizon = int(
            forecast_result["forecast_horizon_hours"]
        )

        model_name = forecast_result["model_name"]

        existing = (
            db.query(Prediction)
            .filter(
                Prediction.station_id == station.id,
                Prediction.horizon == horizon,
                Prediction.model_name == model_name,
                Prediction.target_time == target_time
            )
            .first()
        )

        if existing:
            existing.predicted_pm25 = float(
                forecast_result["forecast_pm25"]
            )

            db.commit()

            return {
                "saved": True,
                "updated": True,
                "prediction_id": existing.id
            }

        prediction = Prediction(
            station_id=station.id,
            horizon=horizon,
            model_name=model_name,
            target_time=target_time,
            predicted_pm25=float(
                forecast_result["forecast_pm25"]
            ),
            lower_bound=None,
            upper_bound=None
        )

        db.add(prediction)
        db.commit()
        db.refresh(prediction)

        return {
            "saved": True,
            "updated": False,
            "prediction_id": prediction.id
        }

    except Exception:
        db.rollback()
        raise

    finally:
        db.close()
