
// ============================================
// AEROSENSE AI - COMPLETE DASHBOARD JAVASCRIPT
// ============================================

const API_BASE = "/api";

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

        "high_episodes",
        "high_severity",
        "high",
        "high_count"

    ]);


    const moderate = getNumber(summary, [

        "moderate_episodes",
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
// DASHBOARD STATION DETAILS
// ============================================

function escapeHTML(value) {
    return String(value ?? "--").replace(/[&<>"']/g, character => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    })[character]);
}


async function openStationDetails() {

    const stationSelect = document.getElementById("stationSelect");
    const panel = document.getElementById("stationDetailsPanel");
    const content = document.getElementById("stationDetailsContent");
    const subtitle = document.getElementById("stationDetailsSubtitle");

    const stationName = stationSelect?.value;

    if (!stationName) {
        alert("Please select a monitoring station first.");
        return;
    }

    panel.style.display = "block";
    panel.scrollIntoView({ behavior: "smooth", block: "start" });

    subtitle.textContent = `Historical analysis for ${stationName}`;
    content.textContent = "Loading station details...";

    const horizon = document.getElementById("forecastHorizon")?.value || "1";

    const results = await Promise.allSettled([

        fetchAPI(
            `/predictions/history/${encodeURIComponent(stationName)}?limit=30`
        ),

        fetchAPI(
            `/episodes/station/${encodeURIComponent(stationName)}`
        ),

        fetchAPI(
            `/forecasts/${encodeURIComponent(stationName)}?horizon=${horizon}`
        )

    ]);

    const history =
        results[0].status === "fulfilled" ? results[0].value : null;

    const episodeData =
        results[1].status === "fulfilled" ? results[1].value : null;

    const forecast =
        results[2].status === "fulfilled" ? results[2].value : null;

    const records = history?.records || [];
    const episodes = episodeData?.results || [];

    const latest = records.length
        ? records[records.length - 1]
        : null;

    const recentEpisodes = [...episodes]
        .sort((a, b) => new Date(b.start_time) - new Date(a.start_time))
        .slice(0, 5);

    const episodeHTML = recentEpisodes.length
        ? recentEpisodes.map(episode => `
            <div class="station-detail-item">
                <strong>${escapeHTML(episode.severity)}</strong>
                <span>${escapeHTML(episode.episode_type)}</span>
                <p>Start: ${escapeHTML(formatDate(episode.start_time))}</p>
                <p>Observed PM2.5: ${escapeHTML(episode.observed_pm25)}</p>
                <p>${escapeHTML(episode.description)}</p>
            </div>
        `).join("")
        : "<p>No detected episodes available for this station.</p>";

    content.innerHTML = `

        <div class="station-details-grid">

            <div class="card">
                <h3>Monitoring Station</h3>
                <p>${escapeHTML(stationName)}</p>
                <small>Historical Beijing air-quality dataset</small>
            </div>

            <div class="card">
                <h3>Latest Actual PM2.5</h3>
                <p>${latest ? escapeHTML(formatNumber(latest.actual_pm25)) : "--"}</p>
                <small>µg/m³</small>
            </div>

            <div class="card">
                <h3>Latest Predicted PM2.5</h3>
                <p>${latest ? escapeHTML(formatNumber(latest.predicted_pm25)) : "--"}</p>
                <small>µg/m³</small>
            </div>

            <div class="card">
                <h3>Detected Episodes</h3>
                <p>${episodeData ? episodes.length : "Unavailable"}</p>
                <small>Recorded for this station</small>
            </div>

            <div class="card">
                <h3>AI Forecast</h3>
                <p>${forecast ? escapeHTML(formatNumber(forecast.forecast_pm25)) : "--"}</p>
                <small>${forecast ? `${escapeHTML(forecast.forecast_horizon_hours)}-hour forecast (µg/m³)` : "Forecast unavailable"}</small>
            </div>

        </div>

        <div class="station-details-section">
            <h3>Recent Pollution Episodes</h3>
            ${episodeHTML}
        </div>

        <div class="station-details-section">
            <h3>Historical Data Information</h3>
            <p>
                Dataset period: March 2013 – February 2017.
                These predictions and forecasts are generated using
                historical observations and are not live sensor readings.
            </p>
        </div>

        ${results.some(result => result.status === "rejected")
            ? `<p class="error-message">
                Some station information could not be loaded.
                Please check the backend connection.
               </p>`
            : ""}

    `;
}

// ============================================
// DASHBOARD - EPISODE ASSESSMENT
// ============================================

let dashboardSelectedEpisodeId = null;
let dashboardEpisodes = [];


function showDashboardAssessmentMessage(message, isError = false) {
    const element = document.getElementById("dashboardAssessmentMessage");

    if (element) {
        element.textContent = message;
        element.style.color = isError ? "#c0392b" : "#16804a";
    }
}


function resetDashboardAssessmentForm() {
    dashboardSelectedEpisodeId = null;

    document.getElementById("assessmentEpisodeSelect").value = "";
    document.getElementById("dashboardAssessmentStatus").value = "Pending";
    document.getElementById("dashboardOfficerObservations").value = "";
    document.getElementById("dashboardRecommendedAction").value = "";

    document.getElementById("assessmentEpisodeDetails").style.display = "none";
    document.getElementById("assessmentEpisodeDetails").textContent = "";

    showDashboardAssessmentMessage("");
}


async function openAddAssessmentPanel() {
    const panel = document.getElementById("addAssessmentPanel");

    panel.style.display = "block";
    panel.scrollIntoView({ behavior: "smooth", block: "start" });

    resetDashboardAssessmentForm();

    const select = document.getElementById("assessmentEpisodeSelect");
    select.innerHTML = '<option value="">Loading detected episodes...</option>';

    try {
        const data = await fetchAPI("/episodes");
        dashboardEpisodes = data.results || [];

        select.innerHTML = "";

        if (!dashboardEpisodes.length) {
            select.innerHTML = '<option value="">No detected episodes available</option>';
            showDashboardAssessmentMessage(
                "No detected episodes are available for assessment.",
                true
            );
            return;
        }

        const placeholder = document.createElement("option");
        placeholder.value = "";
        placeholder.textContent = "Choose a detected episode";
        select.appendChild(placeholder);

        dashboardEpisodes.forEach(episode => {
            const option = document.createElement("option");
            option.value = episode.id;
            option.textContent =
                `#${episode.id} | ${episode.station} | ${episode.severity} | ${formatDate(episode.start_time)}`;

            select.appendChild(option);
        });

        showDashboardAssessmentMessage(
            `${dashboardEpisodes.length} detected episodes available.`
        );

    } catch (error) {
        console.error("Episode loading error:", error);

        select.innerHTML = '<option value="">Unable to load episodes</option>';

        showDashboardAssessmentMessage(
            "Unable to load detected episodes. Check the backend connection.",
            true
        );
    }
}


async function loadDashboardEpisodeAssessment(episodeId) {
    const episode = dashboardEpisodes.find(
        item => String(item.id) === String(episodeId)
    );

    if (!episode) {
        resetDashboardAssessmentForm();
        return;
    }

    dashboardSelectedEpisodeId = episode.id;

    const details = document.getElementById("assessmentEpisodeDetails");

    details.innerHTML = `
        <div class="station-details-section">
            <h3>Selected Episode Details</h3>
            <p><strong>Episode ID:</strong> ${escapeHTML(episode.id)}</p>
            <p><strong>Station:</strong> ${escapeHTML(episode.station)}</p>
            <p><strong>Severity:</strong> ${escapeHTML(episode.severity)}</p>
            <p><strong>Episode Type:</strong> ${escapeHTML(episode.episode_type)}</p>
            <p><strong>Start:</strong> ${escapeHTML(formatDate(episode.start_time))}</p>
            <p><strong>End:</strong> ${escapeHTML(formatDate(episode.end_time))}</p>
            <p><strong>Observed PM2.5:</strong> ${escapeHTML(episode.observed_pm25 ?? "--")}</p>
            <p><strong>Predicted PM2.5:</strong> ${escapeHTML(episode.predicted_pm25 ?? "--")}</p>
        </div>
    `;

    details.style.display = "block";

    document.getElementById("dashboardAssessmentStatus").value = "Pending";
    document.getElementById("dashboardOfficerObservations").value = "";
    document.getElementById("dashboardRecommendedAction").value = "";

    showDashboardAssessmentMessage("Loading existing assessment...");

    try {
        const result = await fetchAPI(
            `/episodes/${episode.id}/assessment`
        );

        if (result && result.episode_id) {
            document.getElementById("dashboardAssessmentStatus").value =
                result.status || "Pending";

            document.getElementById("dashboardOfficerObservations").value =
                result.officer_observations || "";

            document.getElementById("dashboardRecommendedAction").value =
                result.recommended_action || "";

            showDashboardAssessmentMessage(
                "Existing assessment loaded. You can update it."
            );

        } else {
            showDashboardAssessmentMessage(
                "No assessment exists for this episode yet. Complete the form below."
            );
        }

    } catch (error) {
        console.error("Dashboard assessment loading error:", error);

        showDashboardAssessmentMessage(
            "Unable to load the existing assessment. Please try again.",
            true
        );
    }
}


async function saveDashboardAssessment() {
    if (!dashboardSelectedEpisodeId) {
        showDashboardAssessmentMessage(
            "Please select a detected episode first.",
            true
        );
        return;
    }

    const status =
        document.getElementById("dashboardAssessmentStatus").value;

    const observations =
        document.getElementById("dashboardOfficerObservations").value.trim();

    const action =
        document.getElementById("dashboardRecommendedAction").value.trim();

    if (!observations && !action) {
        showDashboardAssessmentMessage(
            "Please enter officer observations or a recommended action.",
            true
        );
        return;
    }

    const button =
        document.getElementById("saveDashboardAssessmentButton");

    button.disabled = true;
    showDashboardAssessmentMessage("Saving assessment...");

    try {
        const response = await fetch(
            `${API_BASE}/episodes/${dashboardSelectedEpisodeId}/assessment`,
            {
                method: "PUT",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    status: status,
                    officer_observations: observations,
                    recommended_action: action
                })
            }
        );

        const result = await response.json();

        if (!response.ok) {
            throw new Error(
                result.detail || "Unable to save assessment."
            );
        }

        showDashboardAssessmentMessage(
            "Assessment saved successfully."
        );

        await loadDashboard();

    } catch (error) {
        console.error("Dashboard assessment saving error:", error);

        showDashboardAssessmentMessage(
            error.message || "Unable to save assessment.",
            true
        );

    } finally {
        button.disabled = false;
    }
}


function closeAddAssessmentPanel() {
    document.getElementById("addAssessmentPanel").style.display = "none";
    resetDashboardAssessmentForm();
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
        // View station details button

    const viewDetailsButton =
        document.getElementById("viewDetailsButton");

    if (viewDetailsButton) {
        viewDetailsButton.addEventListener("click", openStationDetails);
    }


    // Add new episode assessment button

    const addNewButton =
        document.getElementById("addNewButton");

    if (addNewButton) {
        addNewButton.addEventListener("click", openAddAssessmentPanel);
    }

    // Episode selection for dashboard assessment

    const assessmentEpisodeSelect =
        document.getElementById("assessmentEpisodeSelect");

    if (assessmentEpisodeSelect) {
        assessmentEpisodeSelect.addEventListener("change", function () {
            if (this.value) {
                loadDashboardEpisodeAssessment(this.value);
            } else {
                resetDashboardAssessmentForm();
            }
        });
    }

    // Save dashboard assessment

    const saveDashboardAssessmentButton =
        document.getElementById("saveDashboardAssessmentButton");

    if (saveDashboardAssessmentButton) {
        saveDashboardAssessmentButton.addEventListener(
            "click",
            saveDashboardAssessment
        );
    }

    // Close and cancel dashboard assessment

    const closeAddAssessmentButton =
        document.getElementById("closeAddAssessmentButton");

    const cancelDashboardAssessmentButton =
        document.getElementById("cancelDashboardAssessmentButton");

    if (closeAddAssessmentButton) {
        closeAddAssessmentButton.addEventListener(
            "click",
            closeAddAssessmentPanel
        );
    }

    if (cancelDashboardAssessmentButton) {
        cancelDashboardAssessmentButton.addEventListener(
            "click",
            closeAddAssessmentPanel
        );
    }

    // Close station details button

    const closeDetailsButton =
        document.getElementById("closeStationDetailsButton");

    if (closeDetailsButton) {
        closeDetailsButton.addEventListener("click", function () {

            document.getElementById("stationDetailsPanel").style.display = "none";

        });
    }

});

