
from contextlib import asynccontextmanager
from math import sqrt

from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from sqlalchemy import text, func

from backend.database.connection import engine, Base, get_db
from backend.database import models

from backend.services.prediction_service import (
    get_stations,
    predict_station,
    predict_station_history
)

from backend.services.evaluation_service import save_all_evaluations
from backend.services.episode_service import detect_episodes
from backend.services.forecast_service import forecast_station
from backend.services.prediction_storage_service import save_forecast_prediction
from backend.services.alert_service import save_pollution_alert
from backend.services.explainability_service import (
    get_global_explanation,
    get_local_explanation,
    get_feature_importance,
    get_available_explanation_cases
)
from datetime import datetime
from pydantic import BaseModel
from pydantic import BaseModel


class EpisodeAssessmentRequest(BaseModel):
    status: str = "Pending"
    officer_observations: str = ""
    recommended_action: str = ""

# --------------------------------------------------
# 1. DATABASE INITIALIZATION
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield


# --------------------------------------------------
# 2. FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="AeroSense AI",
    description="Air Quality Prediction and Pollution Episode Detection System",
    version="1.0.0",
    lifespan=lifespan
)


# --------------------------------------------------
# 3. CORS CONFIGURATION
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# 4. HOME
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to AeroSense AI",
        "status": "Application running"
    }


# --------------------------------------------------
# 5. HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "project": "AeroSense AI"
    }


# --------------------------------------------------
# 6. DATABASE STATUS
# --------------------------------------------------

@app.get("/db-status")
def database_status(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))

        return {
            "database": "MySQL",
            "status": "connected",
            "database_name": "aerosense_db"
        }

    except Exception as e:
        return {
            "database": "MySQL",
            "status": "error",
            "message": str(e)
        }


# --------------------------------------------------
# 7. GET ALL MONITORING STATIONS
# --------------------------------------------------

@app.get("/api/stations")
def stations():
    station_list = get_stations()

    return {
        "total_stations": len(station_list),
        "stations": station_list
    }


# --------------------------------------------------
# 8. RUN HISTORICAL EVALUATIONS
# --------------------------------------------------

@app.post("/api/evaluations/run")
def run_evaluations(db: Session = Depends(get_db)):
    try:
        return save_all_evaluations(db)

    except Exception as e:
        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# --------------------------------------------------
# 9. GET ALL EVALUATION RECORDS
# --------------------------------------------------

@app.get("/api/evaluations")
def get_all_evaluations(db: Session = Depends(get_db)):
    records = (
        db.query(
            models.PredictionEvaluation,
            models.Station.station_name
        )
        .join(
            models.Station,
            models.PredictionEvaluation.station_id
            == models.Station.id
        )
        .order_by(
            models.PredictionEvaluation.observed_at.desc()
        )
        .all()
    )

    return {
        "total_evaluations": len(records),
        "results": [
            {
                "station": station_name,
                "observed_at": evaluation.observed_at.isoformat(),
                "actual_pm25": evaluation.actual_pm25,
                "predicted_pm25": evaluation.predicted_pm25,
                "absolute_error": evaluation.absolute_error,
                "model_name": evaluation.model_name
            }
            for evaluation, station_name in records
        ]
    }


# --------------------------------------------------
# 10. EVALUATION SUMMARY
# --------------------------------------------------

# --------------------------------------------------
# 10. EVALUATION SUMMARY
# --------------------------------------------------


@app.get("/api/evaluations/summary")
def evaluation_summary(db: Session = Depends(get_db)):

    latest_per_station = (
        db.query(
            models.PredictionEvaluation.station_id,
            func.max(
                models.PredictionEvaluation.observed_at
            ).label("latest_timestamp")
        )
        .group_by(
            models.PredictionEvaluation.station_id
        )
        .subquery()
    )

    records = (
        db.query(models.PredictionEvaluation)
        .join(
            latest_per_station,
            (
                models.PredictionEvaluation.station_id
                == latest_per_station.c.station_id
            )
            & (
                models.PredictionEvaluation.observed_at
                == latest_per_station.c.latest_timestamp
            )
        )
        .all()
    )

    if not records:
        raise HTTPException(
            status_code=404,
            detail="No evaluation records available"
        )

    actual = [r.actual_pm25 for r in records]
    predicted = [r.predicted_pm25 for r in records]

    total = len(records)

    mae = sum(abs(a - p) for a, p in zip(actual, predicted)) / total

    mse = sum((a - p) ** 2 for a, p in zip(actual, predicted)) / total

    rmse = sqrt(mse)

    mean_actual = sum(actual) / total

    total_variance = sum(
        (a - mean_actual) ** 2 for a in actual
    )

    residual_sum = sum(
        (a - p) ** 2 for a, p in zip(actual, predicted)
    )

    r2 = (
        1 - residual_sum / total_variance
        if total_variance > 0
        else None
    )

    return {
        "total_evaluations": total,
        "total_stations": total,
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2_score": round(r2, 4) if r2 is not None else None,
        "note": (
            "Metrics are calculated using the latest stored "
            "historical evaluation for each station. "
            "These are not full test-set performance metrics."
        )
    }

# SAVE HISTORICAL MODEL METRICS TO MYSQL
# --------------------------------------------------

@app.post("/api/metrics/save")
def save_model_metrics(db: Session = Depends(get_db)):
    try:
        summary = evaluation_summary(db)

        model_name = "Random Forest"
        horizon = 0

        metric = db.query(models.ModelMetric).filter(
            models.ModelMetric.model_name == model_name,
            models.ModelMetric.horizon == horizon
        ).first()

        if metric:
            metric.mae = summary["mae"]
            metric.rmse = summary["rmse"]
            metric.r2 = summary["r2_score"]
        else:
            metric = models.ModelMetric(
                model_name=model_name,
                horizon=horizon,
                mae=summary["mae"],
                rmse=summary["rmse"],
                r2=summary["r2_score"]
            )
            db.add(metric)

        db.commit()
        db.refresh(metric)

        return {
            "message": "Model metrics saved successfully",
            "model_name": metric.model_name,
            "horizon": metric.horizon,
            "mae": metric.mae,
            "rmse": metric.rmse,
            "r2": metric.r2
        }

    except HTTPException:
        db.rollback()
        raise

    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=str(e))


# --------------------------------------------------
# 11. GET EVALUATION FOR ONE STATION
# --------------------------------------------------

@app.get("/api/evaluations/{station_name}")
def get_station_evaluation(
    station_name: str,
    db: Session = Depends(get_db)
):
    records = (
        db.query(models.PredictionEvaluation)
        .join(models.Station)
        .filter(
            models.Station.station_name == station_name
        )
        .order_by(
            models.PredictionEvaluation.observed_at.desc()
        )
        .all()
    )

    if not records:
        raise HTTPException(
            status_code=404,
            detail="No evaluation records found for this station"
        )

    return {
        "station": station_name,
        "total_evaluations": len(records),
        "results": [
            {
                "observed_at": record.observed_at.isoformat(),
                "actual_pm25": record.actual_pm25,
                "predicted_pm25": record.predicted_pm25,
                "absolute_error": record.absolute_error,
                "model_name": record.model_name
            }
            for record in records
        ]
    }


# --------------------------------------------------
# 12. POLLUTION EPISODE DETECTION
# --------------------------------------------------

@app.post("/api/episodes/detect")
def run_episode_detection(db: Session = Depends(get_db)):
    try:
        return detect_episodes(db)

    except Exception as e:
        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# --------------------------------------------------
# 13. GET ALL POLLUTION EPISODES
# --------------------------------------------------

@app.get("/api/episodes")
def get_all_episodes(db: Session = Depends(get_db)):
    records = (
        db.query(
            models.PollutionEpisode,
            models.Station.station_name
        )
        .join(
            models.Station,
            models.PollutionEpisode.station_id
            == models.Station.id
        )
        .order_by(
            models.PollutionEpisode.start_time.desc()
        )
        .all()
    )

    return {
        "total_episodes": len(records),
        "results": [
            {
                "id": episode.id,
                "station": station_name,
                "start_time": episode.start_time.isoformat(),
                "end_time": episode.end_time.isoformat(),
                "episode_type": episode.episode_type,
                "severity": episode.severity,
                "observed_pm25": episode.observed_pm25,
                "predicted_pm25": episode.predicted_pm25,
                "residual": episode.residual,
                "description": episode.description
            }
            for episode, station_name in records
        ]
    }
# --------------------------------------------------
# 14. POLLUTION EPISODE SUMMARY
@app.get("/api/episodes/summary")
def episode_summary(db: Session = Depends(get_db)):
    total = db.query(func.count(models.PollutionEpisode.id)).scalar()

    high = db.query(func.count(models.PollutionEpisode.id)).filter(
        models.PollutionEpisode.severity == "High"
    ).scalar()

    moderate = db.query(func.count(models.PollutionEpisode.id)).filter(
        models.PollutionEpisode.severity == "Moderate"
    ).scalar()

    stations = db.query(
        func.count(func.distinct(models.PollutionEpisode.station_id))
    ).scalar()

    return {
        "total_episodes": total,
        "high_episodes": high,
        "moderate_episodes": moderate,
        "total_stations": stations
    }

# --------------------------------------------------
# 15. GET EPISODES FOR ONE STATION
# --------------------------------------------------

@app.get("/api/episodes/station/{station_name}")
def get_station_episodes(
    station_name: str,
    db: Session = Depends(get_db)
):
    records = (
        db.query(models.PollutionEpisode)
        .join(models.Station)
        .filter(
            models.Station.station_name == station_name
        )
        .order_by(
            models.PollutionEpisode.start_time.desc()
        )
        .all()
    )

    if not records:
        raise HTTPException(
            status_code=404,
            detail="No pollution episodes found for this station"
        )

    return {
    "total_episodes": len(records),
    "results": [
        {
            "id": episode.id,
            "station": station_name,
            "start_time": episode.start_time.isoformat(),
            "end_time": episode.end_time.isoformat(),
            "episode_type": episode.episode_type,
            "severity": episode.severity,
            "observed_pm25": episode.observed_pm25,
            "predicted_pm25": episode.predicted_pm25,
            "residual": episode.residual,
            "description": episode.description
        }
        for episode in records
    ]
}

# --------------------------------------------------
# EPISODE ASSESSMENT APIs
# --------------------------------------------------

@app.put("/api/episodes/{episode_id}/assessment")
def save_episode_assessment(
    episode_id: int,
    assessment_data: EpisodeAssessmentRequest,
    db: Session = Depends(get_db)
):
    allowed_statuses = [
        "Pending",
        "Reviewed",
        "Follow-up Required"
    ]

    if assessment_data.status not in allowed_statuses:
        raise HTTPException(
            status_code=400,
            detail="Invalid assessment status"
        )

    episode = db.query(models.PollutionEpisode).filter(
        models.PollutionEpisode.id == episode_id
    ).first()

    if not episode:
        raise HTTPException(
            status_code=404,
            detail="Pollution episode not found"
        )

    assessment = db.query(models.EpisodeAssessment).filter(
        models.EpisodeAssessment.episode_id == episode_id
    ).first()

    if assessment is None:
        assessment = models.EpisodeAssessment(
            episode_id=episode_id
        )
        db.add(assessment)

    assessment.status = assessment_data.status
    assessment.officer_observations = assessment_data.officer_observations
    assessment.recommended_action = assessment_data.recommended_action

    db.commit()
    db.refresh(assessment)

    return {
        "message": "Assessment saved successfully",
        "episode_id": assessment.episode_id,
        "status": assessment.status,
        "officer_observations": assessment.officer_observations,
        "recommended_action": assessment.recommended_action,
        "updated_at": (
            assessment.updated_at.isoformat()
            if assessment.updated_at else None
        )
    }


@app.get("/api/episodes/{episode_id}/assessment")
def get_episode_assessment(
    episode_id: int,
    db: Session = Depends(get_db)
):
    assessment = db.query(models.EpisodeAssessment).filter(
        models.EpisodeAssessment.episode_id == episode_id
    ).first()

    if not assessment:
        return {"assessment": None}

    return {
        "episode_id": assessment.episode_id,
        "status": assessment.status,
        "officer_observations": assessment.officer_observations,
        "recommended_action": assessment.recommended_action,
        "updated_at": (
            assessment.updated_at.isoformat()
            if assessment.updated_at else None
        )
    }


@app.get("/api/assessments")
def get_all_assessments(db: Session = Depends(get_db)):
    records = (
        db.query(
            models.EpisodeAssessment,
            models.PollutionEpisode,
            models.Station.station_name
        )
        .join(
            models.PollutionEpisode,
            models.EpisodeAssessment.episode_id
            == models.PollutionEpisode.id
        )
        .join(
            models.Station,
            models.PollutionEpisode.station_id
            == models.Station.id
        )
        .order_by(models.EpisodeAssessment.updated_at.desc())
        .all()
    )

    return {
        "total_assessments": len(records),
        "results": [
            {
                "episode_id": assessment.episode_id,
                "station": station_name,
                "severity": episode.severity,
                "status": assessment.status,
                "officer_observations": assessment.officer_observations,
                "recommended_action": assessment.recommended_action,
                "updated_at": (
                    assessment.updated_at.isoformat()
                    if assessment.updated_at else None
                )
            }
            for assessment, episode, station_name in records
        ]
    }
# --------------------------------------------------
# 16. GET HISTORICAL PREDICTIONS FOR ALL STATIONS
# --------------------------------------------------

@app.get("/api/predictions")
def all_predictions():
    results = []

    for station in get_stations():
        results.append(
            predict_station(station)
        )

    return {
        "total_stations": len(results),
        "results": results
    }


# --------------------------------------------------
# 18. GET MULTIPLE HISTORICAL PREDICTIONS FOR ONE STATION
# --------------------------------------------------

@app.get("/api/predictions/history/{station_name}")
def station_prediction_history(
    station_name: str,
    limit: int = 30
):
    try:
        if limit < 1 or limit > 500:
            raise HTTPException(
                status_code=400,
                detail="Limit must be between 1 and 500"
            )

        return predict_station_history(
            station_name,
            limit
        )

    except ValueError as e:
        raise HTTPException(
            status_code=404,
            detail=str(e)
        )

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# --------------------------------------------------
# 17. GET HISTORICAL PREDICTION FOR ONE STATION
# --------------------------------------------------

@app.get("/api/predictions/{station_name}")
def station_prediction(station_name: str):
    try:
        return predict_station(station_name)

    except ValueError as e:
        raise HTTPException(
            status_code=404,
            detail=str(e)
        )


# --------------------------------------------------
# 19. FORECAST PM2.5 FOR ONE STATION
# --------------------------------------------------

@app.get("/api/forecasts/{station_name}")
def station_forecast(
    station_name: str,
    horizon: int = 1
):
    if horizon not in (1, 6, 24):
        raise HTTPException(
            status_code=400,
            detail="Forecast horizon must be 1, 6, or 24 hours"
        )

    if station_name not in get_stations():
        raise HTTPException(
            status_code=404,
            detail="Station not found"
        )

    try:
        result = forecast_station(station_name, horizon)
        database_result = save_forecast_prediction(result)
        result["database"] = database_result
        return result

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# --------------------------------------------------
# 20. FORECAST PM2.5 FOR ALL STATIONS
# --------------------------------------------------

@app.get("/api/forecasts")
def all_station_forecasts(horizon: int = 1):

    if horizon not in (1, 6, 24):
        raise HTTPException(
            status_code=400,
            detail="Forecast horizon must be 1, 6, or 24 hours"
        )

    results = []

    for station in get_stations():
        try:
            result = forecast_station(station, horizon)
            database_result = save_forecast_prediction(result)
            result["database"] = database_result
            results.append(result)

        except Exception as e:
            results.append({
                "station": station,
                "error": str(e)
            })

    return {
        "total_stations": len(results),
        "forecast_horizon_hours": horizon,
        "results": results
    }


# --------------------------------------------------
# POLLUTION ALERT API
# --------------------------------------------------

class PollutionAlertRequest(BaseModel):
    station_name: str
    observed_at: datetime
    pm25: float
    severity: str
    message: str


@app.post("/api/alerts/save")
def save_alert(
    alert_data: PollutionAlertRequest,
    db: Session = Depends(get_db)
):
    try:
        return save_pollution_alert(
            db=db,
            station_name=alert_data.station_name,
            observed_at=alert_data.observed_at,
            pm25=alert_data.pm25,
            severity=alert_data.severity,
            message=alert_data.message
        )

    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error))

    except Exception as error:
        db.rollback()
        raise HTTPException(status_code=500, detail=str(error))


# --------------------------------------------------

@app.get("/api/alerts")
def get_saved_alerts(
    station_name: str = None,
    db: Session = Depends(get_db)
):
    try:
        query = (
            db.query(models.PollutionAlert, models.Station.station_name)
            .join(
                models.Station,
                models.PollutionAlert.station_id == models.Station.id
            )
        )

        if station_name:
            query = query.filter(
                models.Station.station_name == station_name
            )

        records = query.order_by(
            models.PollutionAlert.observed_at.desc()
        ).all()

        results = []

        for alert, station in records:
            results.append({
                "id": alert.id,
                "station": station,
                "observed_at": alert.observed_at.isoformat(),
                "pm25": alert.pm25,
                "severity": alert.severity,
                "message": alert.message,
                "email_sent": alert.email_sent,
                "sms_sent": alert.sms_sent,
                "created_at": (
                    alert.created_at.isoformat()
                    if alert.created_at else None
                )
            })

        return {
            "total_alerts": len(results),
            "results": results
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve saved alerts: {str(error)}"
        )

# MODEL EXPLAINABILITY API
# --------------------------------------------------

def validate_explainability_horizon(horizon: int):
    if horizon not in (1, 6, 24):
        raise HTTPException(
            status_code=400,
            detail="Forecast horizon must be 1, 6, or 24 hours"
        )


@app.get("/api/explainability/global/{horizon}")
def explainability_global(horizon: int):
    validate_explainability_horizon(horizon)
    try:
        return get_global_explanation(horizon)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/api/explainability/local/{horizon}")
def explainability_local(
    horizon: int,
    case: str = None,
    station: str = None
):
    validate_explainability_horizon(horizon)
    try:
        return get_local_explanation(
            horizon=horizon,
            case=case,
            station=station
        )
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error))
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/api/explainability/importance/{horizon}")
def explainability_importance(horizon: int):
    validate_explainability_horizon(horizon)
    try:
        return get_feature_importance(horizon)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))


@app.get("/api/explainability/cases/{horizon}")
def explainability_cases(horizon: int):
    validate_explainability_horizon(horizon)
    try:
        return get_available_explanation_cases(horizon)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error))
    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))




# PUBLIC FRONTEND HOSTING
app.mount('/app', StaticFiles(directory='frontend', html=True), name='frontend')
