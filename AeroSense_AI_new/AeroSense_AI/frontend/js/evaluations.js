
const API_BASE = "http://127.0.0.1:8000/api";

let metricsChart = null;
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
        }

        showStatus("Evaluation dashboard loaded successfully.");

    } catch (error) {
        console.error("Dashboard loading error:", error);
        showStatus("Unable to load data. Check the backend.");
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
    setText("stationCount", data.total_stations ?? data.total_evaluations ?? "--");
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

        showStatus(`Prediction details loaded for ${stationName}.`);

    } catch (error) {
        console.error("Station details error:", error);

        setText("stationMAE", "--");
        setText("stationRMSE", "--");
        setText("stationR2", "--");

        showStatus("Could not load station details.");
    }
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
            '<tr><td colspan="4">No evaluation records available.</td></tr>';
        return;
    }

    records.forEach(record => {
        const row = document.createElement("tr");

        const values = [
            record.station || record.station_name || "Unknown",
            formatNumber(record.actual_pm25),
            formatNumber(record.predicted_pm25),
            formatNumber(record.absolute_error)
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
// OVERALL METRICS CHART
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
            labels: ["MAE", "RMSE", "R² Score"],

            datasets: [{
                label: "Evaluation Metrics",
                data: [
                    Number(data.mae) || 0,
                    Number(data.rmse) || 0,
                    Number(data.r2_score) || 0
                ],
                backgroundColor: [
                    "#2563eb",
                    "#f97316",
                    "#16a34a"
                ],
                borderRadius: 7
            }]
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    display: false
                }
            },

            scales: {
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: "Metric Value"
                    }
                }
            }
        }
    });
}

// ======================================
// HELPERS
// ======================================

function formatNumber(value) {
    if (value === null || value === undefined || value === "") {
        return "--";
    }

    const number = Number(value);

    return Number.isFinite(number)
        ? number.toFixed(2)
        : String(value);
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
