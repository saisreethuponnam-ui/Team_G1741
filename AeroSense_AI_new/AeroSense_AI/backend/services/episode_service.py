
import numpy as np
import pandas as pd

from backend.database.models import Station, PollutionEpisode

from backend.services.prediction_service import (
    load_model,
    load_dataset,
    get_model_features
)


def detect_episodes(db):

    model = load_model()
    df = load_dataset()
    feature_names = get_model_features()

    detected_count = 0
    skipped_count = 0
    results = []

    station_names = sorted(df["station"].dropna().unique())

    for station_name in station_names:

        station_data = df[
            df["station"] == station_name
        ].copy()

        station_data = station_data.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        station_data = station_data.dropna(
            subset=feature_names + ["PM2.5", "timestamp"]
        )

        if station_data.empty:
            continue

        # Predict in batches to control memory usage
        predictions = []

        for start in range(0, len(station_data), 5000):
            batch = station_data.iloc[
                start:start + 5000
            ][feature_names]

            predictions.extend(
                model.predict(batch).tolist()
            )

        station_data["predicted_pm25"] = predictions

        # Calculate prediction residuals
        station_data["residual"] = (
            station_data["PM2.5"]
            - station_data["predicted_pm25"]
        )

        station_data["deviation"] = (
            station_data["residual"]
            .sub(station_data["residual"].median())
            .abs()
        )

        # Robust statistical anomaly threshold
        residual_median = station_data["residual"].median()

        mad = np.median(
            np.abs(
                station_data["residual"] - residual_median
            )
        )

        threshold = 3 * 1.4826 * mad

        percentile_threshold = station_data[
            "deviation"
        ].quantile(0.995)

        threshold = max(
            threshold,
            percentile_threshold,
            0.01
        )

        # Identify unusual observations
        station_data["is_anomaly"] = (
            station_data["deviation"] > threshold
        )

        anomalies = station_data[
            station_data["is_anomaly"]
        ].copy()

        if anomalies.empty:
            continue

        # Find corresponding station in MySQL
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

        # Group consecutive hourly anomalies into episodes
        anomalies = anomalies.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        groups = []
        current_group = [anomalies.iloc[0]]

        for i in range(1, len(anomalies)):

            previous_time = pd.Timestamp(
                current_group[-1]["timestamp"]
            )

            current_time = pd.Timestamp(
                anomalies.iloc[i]["timestamp"]
            )

            if current_time - previous_time == pd.Timedelta(hours=1):
                current_group.append(anomalies.iloc[i])
            else:
                groups.append(current_group)
                current_group = [anomalies.iloc[i]]

        groups.append(current_group)

        for group in groups:

            episode_df = pd.DataFrame(group)

            # Select the observation with maximum deviation
            representative = episode_df.loc[
                episode_df["deviation"].idxmax()
            ]

            start_time = pd.Timestamp(
                episode_df.iloc[0]["timestamp"]
            ).to_pydatetime()

            end_time = pd.Timestamp(
                episode_df.iloc[-1]["timestamp"]
            ).to_pydatetime()

            residual = float(
                representative["residual"]
            )

            observed = float(
                representative["PM2.5"]
            )

            predicted = float(
                representative["predicted_pm25"]
            )

            deviation = float(
                representative["deviation"]
            )

            episode_type = (
                "Positive PM2.5 deviation"
                if residual > residual_median
                else "Negative PM2.5 deviation"
            )

            severity = (
                "High"
                if deviation >= 2 * threshold
                else "Moderate"
            )

            description = (
                f"Observed PM2.5 was {observed:.2f}, "
                f"while predicted PM2.5 was {predicted:.2f}. "
                f"Residual: {residual:.2f}. "
                f"Detected using a robust statistical "
                f"threshold for this station."
            )

            # Avoid saving duplicate episodes
            existing = db.query(PollutionEpisode).filter(
                PollutionEpisode.station_id == station.id,
                PollutionEpisode.start_time == start_time,
                PollutionEpisode.end_time == end_time,
                PollutionEpisode.episode_type == episode_type
            ).first()

            if existing:
                skipped_count += 1
                continue

            episode = PollutionEpisode(
                station_id=station.id,
                start_time=start_time,
                end_time=end_time,
                episode_type=episode_type,
                severity=severity,
                observed_pm25=observed,
                predicted_pm25=predicted,
                residual=residual,
                description=description
            )

            db.add(episode)
            detected_count += 1

            results.append({
                "station": station_name,
                "start_time": start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "episode_type": episode_type,
                "severity": severity,
                "observed_pm25": round(observed, 2),
                "predicted_pm25": round(predicted, 2),
                "residual": round(residual, 2)
            })

    db.commit()

    return {
        "total_stations_analyzed": len(station_names),
        "episodes_detected": detected_count,
        "duplicates_skipped": skipped_count,
        "results": results
    }
