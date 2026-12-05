
from sqlalchemy import (
    Column, Integer, String, Float, DateTime,
    ForeignKey, Text, UniqueConstraint, Index
)
from sqlalchemy.sql import func

from backend.database.connection import Base


class Station(Base):
    __tablename__ = "stations"

    id = Column(Integer, primary_key=True, index=True)
    station_name = Column(String(100), unique=True, nullable=False)
    city = Column(String(100), default="Beijing")
    country = Column(String(100), default="China")
    latitude = Column(Float)
    longitude = Column(Float)


class AirQualityRecord(Base):
    __tablename__ = "air_quality_records"

    id = Column(Integer, primary_key=True, index=True)
    station_id = Column(Integer, ForeignKey("stations.id"), nullable=False)
    observed_at = Column(DateTime, nullable=False)

    pm25 = Column(Float)
    pm10 = Column(Float)
    so2 = Column(Float)
    no2 = Column(Float)
    co = Column(Float)
    o3 = Column(Float)

    temperature = Column(Float)
    pressure = Column(Float)
    dew_point = Column(Float)
    rainfall = Column(Float)
    wind_speed = Column(Float)

    __table_args__ = (
        UniqueConstraint("station_id", "observed_at"),
        Index("idx_observed_at", "observed_at"),
    )


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    station_id = Column(Integer, ForeignKey("stations.id"))
    horizon = Column(Integer)
    model_name = Column(String(100))
    target_time = Column(DateTime)
    predicted_pm25 = Column(Float)
    lower_bound = Column(Float)
    upper_bound = Column(Float)
    created_at = Column(DateTime, server_default=func.now())

    __table_args__ = (
        UniqueConstraint(
            "station_id",
            "horizon",
            "model_name",
            "target_time",
            name="uq_prediction_forecast"
        ),
    )


class PollutionEpisode(Base):
    __tablename__ = "pollution_episodes"

    id = Column(Integer, primary_key=True, index=True)
    station_id = Column(Integer, ForeignKey("stations.id"))
    start_time = Column(DateTime)
    end_time = Column(DateTime)
    episode_type = Column(String(50))
    severity = Column(String(30))
    observed_pm25 = Column(Float)
    predicted_pm25 = Column(Float)
    residual = Column(Float)
    description = Column(Text)


class ModelMetric(Base):
    __tablename__ = "model_metrics"

    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String(100))
    horizon = Column(Integer)
    mae = Column(Float)
    rmse = Column(Float)
    r2 = Column(Float)
    evaluated_at = Column(DateTime, server_default=func.now())


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(100), unique=True, nullable=False)
    email = Column(String(150), unique=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(30), default="analyst")
    created_at = Column(DateTime, server_default=func.now())


# NEW MODEL: Historical prediction evaluation results
class PredictionEvaluation(Base):
    __tablename__ = "prediction_evaluations"

    id = Column(Integer, primary_key=True, index=True)

    station_id = Column(
        Integer,
        ForeignKey("stations.id"),
        nullable=False
    )

    observed_at = Column(DateTime, nullable=False)

    actual_pm25 = Column(Float, nullable=False)
    predicted_pm25 = Column(Float, nullable=False)
    absolute_error = Column(Float, nullable=False)

    model_name = Column(String(100), default="Random Forest")

    created_at = Column(
        DateTime,
        server_default=func.now()
    )

    __table_args__ = (
        UniqueConstraint(
            "station_id",
            "observed_at",
            "model_name",
            name="uq_prediction_evaluation"
        ),
    )


class PollutionAlert(Base):
    __tablename__ = "pollution_alerts"

    id = Column(Integer, primary_key=True, index=True)
    station_id = Column(Integer, ForeignKey("stations.id"), nullable=False)
    observed_at = Column(DateTime, nullable=False)
    pm25 = Column(Float, nullable=False)
    severity = Column(String(30), nullable=False)
    message = Column(Text, nullable=True)
    email_sent = Column(Integer, nullable=True, default=0)
    sms_sent = Column(Integer, nullable=True, default=0)
    created_at = Column(DateTime, server_default=func.now())

    __table_args__ = (
        UniqueConstraint(
            "station_id",
            "observed_at",
            name="uq_pollution_alert_station_time"
        ),
    )
class EpisodeAssessment(Base):
    __tablename__ = "episode_assessments"

    id = Column(Integer, primary_key=True, index=True)

    episode_id = Column(
        Integer,
        ForeignKey("pollution_episodes.id"),
        nullable=False,
        unique=True
    )

    status = Column(
        String(50),
        nullable=False,
        default="Pending"
    )

    officer_observations = Column(Text, nullable=True)

    recommended_action = Column(Text, nullable=True)

    updated_at = Column(
        DateTime,
        server_default=func.now(),
        onupdate=func.now()
    )
