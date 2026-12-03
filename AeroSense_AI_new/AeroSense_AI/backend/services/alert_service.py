
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError

from backend.database.models import (
    Station,
    PollutionAlert
)


def save_pollution_alert(
    db: Session,
    station_name: str,
    observed_at,
    pm25: float,
    severity: str,
    message: str
):
    station = db.query(Station).filter(
        Station.station_name == station_name
    ).first()

    if station is None:
        raise ValueError(f"Station not found: {station_name}")

    existing = db.query(PollutionAlert).filter(
        PollutionAlert.station_id == station.id,
        PollutionAlert.observed_at == observed_at
    ).first()

    if existing:
        return {
            "saved": False,
            "message": "Alert already exists",
            "alert_id": existing.id
        }

    alert = PollutionAlert(
        station_id=station.id,
        observed_at=observed_at,
        pm25=pm25,
        severity=severity,
        message=message,
        email_sent=0,
        sms_sent=0
    )

    try:
        db.add(alert)
        db.commit()
        db.refresh(alert)

        return {
            "saved": True,
            "message": "Pollution alert saved successfully",
            "alert_id": alert.id,
            "station": station_name,
            "pm25": alert.pm25,
            "severity": alert.severity
        }

    except IntegrityError:
        db.rollback()

        existing = db.query(PollutionAlert).filter(
            PollutionAlert.station_id == station.id,
            PollutionAlert.observed_at == observed_at
        ).first()

        if existing:
            return {
                "saved": False,
                "message": "Alert already exists",
                "alert_id": existing.id
            }

        raise

    except Exception:
        db.rollback()
        raise
