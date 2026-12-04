
// ============================================
// AEROSENSE AI - COMPLETE DASHBOARD JAVASCRIPT
// ============================================

const API_BASE = "http://127.0.0.1:8000/api";

let predictionChart = null;
let episodeChart = null;


// ============================================
// API HELPER
// ============================================

async function fetchAPI(endpoint) {

    const response = await fetch(`${API_BASE}${endpoint}`);

    if (!response.ok) {
        throw new Error(`API error: ${response.status}`);
    }

    return await response.json();
}


// ============================================
// HELPER FUNCTIONS
// ============================================

function setText(id, value) {

    const element = document.getElementById(id);

    if (element) {
        element.textContent = value;
    }
}


function getNumber(data, keys, fallback = 0) {

    for (const key of keys) {

        const value = data?.[key];

        if (
            value !== undefined &&
            value !== null &&
            Number.isFinite(Number(value))
        ) {
            return Number(value);
        }
    }

    return fallback;
}


function formatNumber(value, digits = 2) {

    const number = Number(value);

    return Number.isFinite(number)
        ? number.toFixed(digits)
        : "--";
}


function formatDate(value) {

    if (!value) return "--";

    const date = new Date(value);

    return Number.isNaN(date.getTime())
        ? value
        : date.toLocaleString();
}


// ============================================
// LOAD DASHBOARD
// ============================================

async function loadDashboard() {

    const requests = await Promise.allSettled([
        fetchAPI("/stations"),
        fetchAPI("/evaluations"),
        fetchAPI("/evaluations/summary"),
        fetchAPI("/episodes/summary")
    ]);

    // Monitoring stations
    if (requests[0].status === "fulfilled") {

        const stationData = requests[0].value;

        const stations = Array.isArray(stationData)
            ? stationData
            : stationData.stations || [];

        setText(
            "stationCount",
            stationData.total_stations ?? stations.length
        );

        populateStations(stations);

    } else {
        console.error("Station loading failed:", requests[0].reason);
    }


    // Evaluation count
    if (requests[1].status === "fulfilled") {

        const evaluationData = requests[1].value;

        const evaluationCount =
            evaluationData.total_evaluations ??
            evaluationData.results?.length ??
            evaluationData.length ??
            0;

        setText("evaluationCount", evaluationCount);

    } else {
        console.error("Evaluation loading failed:", requests[1].reason);
    }


    // Model evaluation metrics
    if (requests[2].status === "fulfilled") {

        updateEvaluationMetrics(requests[2].value);

    } else {
        console.error("Metrics loading failed:", requests[2].reason);
    }


    // Pollution episode information
    if (requests[3].status === "fulfilled") {

        updateEpisodeSummary(requests[3].value);

    } else {
        console.error("Episode summary loading failed:", requests[3].reason);
    }

}

// ============================================
// STATION DROPDOWN
// ============================================

function populateStations(stations) {

    const select = document.getElementById("stationSelect");

    if (!select) return;


    const previousValue = select.value;

    select.innerHTML = "";


    if (!Array.isArray(stations) || stations.length === 0) {

        select.innerHTML =
            '<option value="">No stations available</option>';

        return;

    }


    stations.forEach(station => {

        const name = typeof station === "string"
            ? station
            : station.station_name || station.name;


        if (!name) return;


        const option = document.createElement("option");

        option.value = name;
        option.textContent = name;

        select.appendChild(option);

    });


    // Restore previous selection

    if (
        previousValue &&
        [...select.options].some(
            option => option.value === previousValue
        )
    ) {

        select.value = previousValue;

    }


    // Station selection event

    select.onchange = function () {

        loadStationPrediction(this.value);

        loadStationForecast(this.value);

    };


    // Load selected station

    if (select.value) {

        loadStationPrediction(select.value);

        loadStationForecast(select.value);

    }

}


// ============================================
// MODEL EVALUATION METRICS
// ============================================

function updateEvaluationMetrics(data) {

    const summary = data.summary || data;


    const mae = getNumber(summary, [

        "average_mae",
        "avg_mae",
        "mae"

    ]);


    const rmse = getNumber(summary, [

        "average_rmse",
        "avg_rmse",
        "rmse"

    ]);


    const r2 = getNumber(summary, [

        "average_r2",
        "avg_r2",
        "r2",
        "r2_score",
        "average_r2_score"

    ]);


    setText("maeValue", formatNumber(mae));

    setText("rmseValue", formatNumber(rmse));

    setText("r2Value", formatNumber(r2));

    setText("modelScore", formatNumber(r2, 3));

}


// ============================================
// POLLUTION EPISODE SUMMARY
// ============================================

function updateEpisodeSummary(data) {

    const summary = data.summary || data;


    const total = getNumber(summary, [

        "total_episodes",
        "total",
        "episode_count",
        "total_anomalies"

    ]);


    const high = getNumber(summary, [

        "high_severity",
        "high",
        "high_count"

    ]);


    const moderate = getNumber(summary, [

        "moderate_severity",
        "moderate",
        "moderate_count"

    ]);


    setText("episodeCount", total);

    setText("highEpisodes", high.toLocaleString());

    setText("moderateEpisodes", moderate.toLocaleString());


    loadEpisodeChart(high, moderate);

}


// ============================================
// EPISODE SEVERITY DOUGHNUT CHART
// ============================================

function loadEpisodeChart(high, moderate) {

    const canvas = document.getElementById("episodeChart");

    if (!canvas || typeof Chart === "undefined") return;


    if (episodeChart) {

        episodeChart.destroy();

    }


    episodeChart = new Chart(canvas, {

        type: "doughnut",

        data: {

            labels: [

                "High Severity",
                "Moderate Severity"

            ],

            datasets: [{

                data: [high, moderate],

                backgroundColor: [

                    "#e45b65",
                    "#f0a035"

                ],

                borderWidth: 0,

                hoverOffset: 8

            }]

        },


        options: {

            responsive: true,

            maintainAspectRatio: false,

            plugins: {

                legend: {

                    position: "bottom"

                },

                tooltip: {

                    callbacks: {

                        label: function (context) {

                            return `${context.label}: ${context.raw}`;

                        }

                    }

                }

            }

        }

    });

}


// ============================================
// LOAD HISTORICAL STATION PREDICTIONS
// ============================================

async function loadStationPrediction(stationName) {

    if (!stationName) return;


    try {

        setText(
            "predictionInfo",
            "Loading historical predictions..."
        );


        const data = await fetchAPI(

            `/predictions/history/${encodeURIComponent(stationName)}?limit=30`

        );


        console.log("Historical prediction response:", data);


        drawPredictionChart(data);


    } catch (error) {

        console.error("Prediction loading error:", error);


        setText(

            "predictionInfo",

            "Unable to load historical predictions for this station."

        );

    }

}


// ============================================
// PM2.5 HISTORICAL PREDICTION CHART
// ============================================

function drawPredictionChart(data) {

    const canvas = document.getElementById("predictionChart");


    if (!canvas || typeof Chart === "undefined") {

        console.error("Chart.js or prediction canvas is unavailable.");

        return;

    }


    // Read historical records from API response

    const records = Array.isArray(data)

        ? data

        : data.records || [];


    if (records.length === 0) {

        setText(

            "predictionInfo",

            "No historical prediction records available."

        );


        if (predictionChart) {

            predictionChart.destroy();

            predictionChart = null;

        }

        return;

    }


    // Prepare chart data

    const validRecords = records.filter(record =>

        Number.isFinite(Number(record.actual_pm25)) &&

        Number.isFinite(Number(record.predicted_pm25))

    );


    const labels = validRecords.map(record => {

        const date = new Date(record.timestamp);

        return Number.isNaN(date.getTime())

            ? record.timestamp

            : date.toLocaleString();

    });


    const actualValues = validRecords.map(record =>

        Number(record.actual_pm25)

    );


    const predictedValues = validRecords.map(record =>

        Number(record.predicted_pm25)

    );


    if (validRecords.length === 0) {

        setText(

            "predictionInfo",

            "No valid PM2.5 values found."

        );

        return;

    }


    // Remove previous chart

    if (predictionChart) {

        predictionChart.destroy();

    }


    // Create new historical chart

    predictionChart = new Chart(canvas, {

        type: "line",

        data: {

            labels: labels,

            datasets: [

                {

                    label: "Actual PM2.5",

                    data: actualValues,

                    borderColor: "#167c9b",

                    backgroundColor: "#167c9b",

                    pointRadius: 3,

                    pointHoverRadius: 6,

                    tension: 0.25

                },

                {

                    label: "Predicted PM2.5",

                    data: predictedValues,

                    borderColor: "#e49a35",

                    backgroundColor: "#e49a35",

                    pointRadius: 3,

                    pointHoverRadius: 6,

                    tension: 0.25

                }

            ]

        },


        options: {

            responsive: true,

            maintainAspectRatio: false,

            interaction: {

                intersect: false,

                mode: "index"

            },


            plugins: {

                legend: {

                    position: "bottom"

                },

                tooltip: {

                    callbacks: {

                        label: function (context) {

                            return `${context.dataset.label}: ${context.raw} µg/m³`;

                        }

                    }

                }

            },


            scales: {

                y: {

                    beginAtZero: true,

                    title: {

                        display: true,

                        text: "PM2.5 (µg/m³)"

                    }

                },


                x: {

                    title: {

                        display: true,

                        text: "Historical Timestamp"

                    },

                    ticks: {

                        maxTicksLimit: 8,

                        maxRotation: 45,

                        minRotation: 0

                    }

                }

            }

        }

    });


    // Display latest historical observation

    const latestRecord = validRecords[validRecords.length - 1];


    setText(

        "predictionInfo",

        `Station: ${data.station || latestRecord.station || "Selected station"} | ` +

        `Latest Actual PM2.5: ${formatNumber(latestRecord.actual_pm25)} | ` +

        `Latest Predicted PM2.5: ${formatNumber(latestRecord.predicted_pm25)} | ` +

        `Absolute Error: ${formatNumber(latestRecord.absolute_error)} | ` +

        `Records: ${validRecords.length}`

    );


    console.log(

        `Successfully plotted ${validRecords.length} historical records.`

    );

}


// ============================================
// LOAD AI-BASED PM2.5 FORECAST
// ============================================

async function loadStationForecast(stationName) {

    if (!stationName) return;


    const horizonSelect =
        document.getElementById("forecastHorizon");


    const horizon = horizonSelect
        ? horizonSelect.value
        : "1";


    setText("forecastValue", "--");

    setText("forecastStation", stationName);

    setText("forecastHours", `${horizon} Hours`);

    setText("forecastOrigin", "Forecast origin: Loading...");

    setText("forecastTarget", "Target time: Loading...");

    setText("forecastModel", "Model: Loading...");

    setText("forecastInfo", "Generating forecast...");


    try {

        const data = await fetchAPI(

            `/forecasts/${encodeURIComponent(stationName)}?horizon=${horizon}`

        );


        console.log("AI forecast response:", data);


        displayForecast(data);


    } catch (error) {

        console.error("Forecast loading error:", error);


        setText("forecastValue", "--");

        setText("forecastOrigin", "Forecast origin: unavailable");

        setText("forecastTarget", "Target time: unavailable");

        setText("forecastModel", "Model: unavailable");

        setText(

            "forecastInfo",

            "Unable to load the forecast. Check the FastAPI server and forecast endpoint."

        );

    }

}


// ============================================
// DISPLAY FORECAST RESULTS
// ============================================

function displayForecast(data) {

    const value = Number(data.forecast_pm25);


    setText(

        "forecastValue",

        Number.isFinite(value)

            ? formatNumber(value)

            : "--"

    );


    setText(

        "forecastStation",

        data.station || "--"

    );


    setText(

        "forecastHours",

        `${data.forecast_horizon_hours ?? "--"} Hours`

    );


    setText(

        "forecastOrigin",

        `Forecast origin: ${formatDate(data.forecast_origin)}`

    );


    setText(

        "forecastTarget",

        `Target time: ${formatDate(data.target_time)}`

    );


    setText(

        "forecastModel",

        `Model: ${data.model_name || "--"} (${data.model_type || "ML model"})`

    );


    setText(

        "forecastInfo",

        `Dataset: ${data.dataset || "Historical dataset"} | Location: ${data.dataset_location || "Not specified"} | Pollutant: ${data.pollutant || "PM2.5"} (${data.unit || "µg/m³"})`

    );

}


// ============================================
// FORECAST HORIZON SELECTION
// ============================================

function setupForecastControls() {

    const horizonSelect =
        document.getElementById("forecastHorizon");


    const stationSelect =
        document.getElementById("stationSelect");


    if (!horizonSelect) return;


    horizonSelect.addEventListener("change", function () {

        const stationName = stationSelect?.value;


        if (stationName) {

            loadStationForecast(stationName);

        }

    });

}


// ============================================
// REFRESH DASHBOARD
// ============================================

document.addEventListener("DOMContentLoaded", function () {


    // Load dashboard information

    loadDashboard();


    // Setup forecast selector

    setupForecastControls();


    // Refresh button

    const refreshButton =
        document.getElementById("refreshButton");


    if (refreshButton) {

        refreshButton.addEventListener("click", function () {

            loadDashboard();

        });

    }

});
