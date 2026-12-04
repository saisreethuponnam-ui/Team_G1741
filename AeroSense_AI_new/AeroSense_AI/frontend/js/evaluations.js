const API_BASE = "http://127.0.0.1:8000/api";

let metricsChart = null;
let r2Chart = null;
let evaluationRecords = [];

// ======================================
// INITIALIZATION
// ======================================

document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("stationSelect")
        ?.addEventListener("change", event => {
            if (event.target.value) {
                loadStationEvaluation(event.target.value);
            }
        });

    document.getElementById("refreshButton")
        ?.addEventListener("click", loadEvaluationDashboard);

    loadEvaluationDashboard();
});

// ======================================
// API HELPER
// ======================================

async function fetchAPI(endpoint) {
    const response = await fetch(`${API_BASE}${endpoint}`);

    if (!response.ok) {
        throw new Error(`API Error: ${response.status}`);
    }

    return response.json();
}

// ======================================
// LOAD DASHBOARD
// ======================================

async function loadEvaluationDashboard() {
    showStatus("Loading evaluation data...");

    try {
        const [summary, stations, evaluations] = await Promise.all([
            fetchAPI("/evaluations/summary"),
            fetchAPI("/stations"),
            fetchAPI("/evaluations")
        ]);

        updateOverallMetrics(summary);
        renderMetricsChart(summary);
        renderR2Chart(summary);

        const stationList = Array.isArray(stations)
            ? stations
            : stations.stations || [];

        populateStations(stationList);

        evaluationRecords = extractRecords(evaluations);
        renderEvaluationTable(evaluationRecords);

        const dropdown = document.getElementById("stationSelect");

        if (dropdown && dropdown.options.length > 1) {
            dropdown.selectedIndex = 1;
            await loadStationEvaluation(dropdown.value);
        } else {
            clearStationDetails();
        }

        showStatus("Evaluation dashboard loaded successfully.");

    } catch (error) {
        console.error("Dashboard loading error:", error);
        showStatus("Unable to load evaluation data. Check the backend.");
    }
}

// ======================================
// EXTRACT RECORDS
// ======================================

function extractRecords(data) {
    if (Array.isArray(data)) return data;

    return data.results ||
           data.evaluations ||
           data.records ||
           data.items ||
           [];
}

// ======================================
// OVERALL METRICS
// ======================================

function updateOverallMetrics(data) {
    setText("maeValue", formatNumber(data.mae));
    setText("rmseValue", formatNumber(data.rmse));
    setText("r2Value", formatNumber(data.r2_score));

    setText(
        "stationCount",
        data.total_stations ?? data.total_evaluations ?? "--"
    );
}

// ======================================
// STATION DROPDOWN
// ======================================

function populateStations(stations) {
    const dropdown = document.getElementById("stationSelect");

    if (!dropdown) return;

    dropdown.innerHTML = '<option value="">Select a station</option>';

    stations.forEach(station => {
        const name = typeof station === "string"
            ? station
            : station.station_name || station.name || station.station;

        if (!name) return;

        const option = document.createElement("option");
        option.value = name;
        option.textContent = name;

        dropdown.appendChild(option);
    });
}

// ======================================
// STATION-WISE PREDICTION DETAILS
// ======================================

async function loadStationEvaluation(stationName) {
    showStatus(`Loading ${stationName}...`);

    try {
        const data = await fetchAPI(
            `/evaluations/${encodeURIComponent(stationName)}`
        );

        const records = extractRecords(data);
        const record = records[0];

        if (!record) {
            throw new Error("No evaluation record found.");
        }

        setText("stationMAE", formatNumber(record.actual_pm25));
        setText("stationRMSE", formatNumber(record.predicted_pm25));
        setText("stationR2", formatNumber(record.absolute_error));

        setText(
            "stationObservedAt",
            formatTimestamp(record.observed_at)
        );

        setText(
            "stationModelName",
            record.model_name || "--"
        );

        showStatus(`Prediction details loaded for ${stationName}.`);

    } catch (error) {
        console.error("Station details error:", error);
        clearStationDetails();
        showStatus("Could not load station details.");
    }
}

// ======================================
// CLEAR STATION DETAILS
// ======================================

function clearStationDetails() {
    setText("stationMAE", "--");
    setText("stationRMSE", "--");
    setText("stationR2", "--");
    setText("stationObservedAt", "--");
    setText("stationModelName", "--");
}

// ======================================
// EVALUATION HISTORY TABLE
// ======================================

function renderEvaluationTable(records) {
    const tbody = document.getElementById("evaluationTableBody");

    if (!tbody) return;

    tbody.innerHTML = "";

    if (!records.length) {
        tbody.innerHTML =
            '<tr><td colspan="5">No evaluation records available.</td></tr>';
        return;
    }

    records.forEach(record => {
        const row = document.createElement("tr");

        const values = [
            record.station || record.station_name || "Unknown",
            formatNumber(record.actual_pm25),
            formatNumber(record.predicted_pm25),
            formatNumber(record.absolute_error),
            formatTimestamp(record.observed_at)
        ];

        values.forEach(value => {
            const cell = document.createElement("td");
            cell.textContent = value;
            row.appendChild(cell);
        });

        tbody.appendChild(row);
    });
}

// ======================================
// MAE AND RMSE CHART
// ======================================

function renderMetricsChart(data) {
    const canvas = document.getElementById("metricsChart");

    if (!canvas || typeof Chart === "undefined") return;

    if (metricsChart) {
        metricsChart.destroy();
    }

    metricsChart = new Chart(canvas, {
        type: "bar",

        data: {
            labels: ["MAE", "RMSE"],

            datasets: [{
                label: "Prediction Error (µg/m³)",
                data: [
                    chartValue(data.mae),
                    chartValue(data.rmse)
                ],
                backgroundColor: ["#2563eb", "#f97316"],
                borderRadius: 7
            }]
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    display: true
                }
            },

            scales: {
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: "Error (µg/m³)"
                    }
                }
            }
        }
    });
}

// ======================================
// R² CHART
// ======================================

function renderR2Chart(data) {
    const canvas = document.getElementById("r2Chart");

    if (!canvas || typeof Chart === "undefined") return;

    if (r2Chart) {
        r2Chart.destroy();
    }

    const value = chartValue(data.r2_score);

    r2Chart = new Chart(canvas, {
        type: "bar",

        data: {
            labels: ["R² Score"],

            datasets: [{
                label: "Model Fit Score",
                data: [value],
                backgroundColor: ["#16a34a"],
                borderRadius: 7
            }]
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    display: true
                }
            },

            scales: {
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: "R² Score"
                    }
                }
            }
        }
    });
}

// ======================================
// HELPERS
// ======================================

function chartValue(value) {
    if (value === null || value === undefined || value === "") {
        return null;
    }

    const number = Number(value);

    return Number.isFinite(number) ? number : null;
}

function formatNumber(value) {
    if (value === null || value === undefined || value === "") {
        return "--";
    }

    const number = Number(value);

    return Number.isFinite(number)
        ? number.toFixed(2)
        : String(value);
}

function formatTimestamp(value) {
    if (!value) return "--";

    const date = new Date(value);

    if (Number.isNaN(date.getTime())) {
        return String(value);
    }

    return date.toLocaleString();
}

function setText(id, value) {
    const element = document.getElementById(id);

    if (element) {
        element.textContent = value;
    }
}

function showStatus(message) {
    setText("statusMessage", message);
}
