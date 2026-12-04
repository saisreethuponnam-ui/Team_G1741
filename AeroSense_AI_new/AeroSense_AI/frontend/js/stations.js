
const API_BASE = "http://127.0.0.1:8000/api";

let stationChart = null;
let currentStation = "";

document.addEventListener("DOMContentLoaded", () => {
    loadStations();

    document.getElementById("stationSelect").addEventListener("change", (event) => {
        currentStation = event.target.value;

        if (currentStation) {
            loadStationDetails(currentStation);
        }
    });

    document.getElementById("refreshButton").addEventListener("click", () => {
        if (currentStation) {
            loadStationDetails(currentStation);
        } else {
            loadStations();
        }
    });
});

async function fetchAPI(endpoint) {
    const response = await fetch(`${API_BASE}${endpoint}`);

    if (!response.ok) {
        throw new Error(`API error: ${response.status}`);
    }

    return await response.json();
}

function getStationName(station) {
    if (typeof station === "string") return station;

    return station.station_name ||
           station.name ||
           station.station ||
           "";
}

async function loadStations() {
    const dropdown = document.getElementById("stationSelect");

    try {
        const data = await fetchAPI("/stations");
        const stations = Array.isArray(data) ? data : (data.stations || []);

        dropdown.innerHTML = "";

        stations.forEach(station => {
            const name = getStationName(station);

            if (!name) return;

            const option = document.createElement("option");
            option.value = name;
            option.textContent = name;
            dropdown.appendChild(option);
        });

        if (dropdown.options.length > 0) {
            currentStation = dropdown.value;
            await loadStationDetails(currentStation);
        } else {
            dropdown.innerHTML = '<option value="">No stations available</option>';
        }

    } catch (error) {
        console.error("Station loading error:", error);
        dropdown.innerHTML = '<option value="">Unable to load stations</option>';
        showStatus("Could not connect to the backend. Check that FastAPI is running.");
    }
}

async function loadStationDetails(stationName) {
    showStatus(`Loading data for ${stationName}...`);

    try {
        const encodedName = encodeURIComponent(stationName);

        const [historyResult, evaluationResult, episodeResult] =
            await Promise.allSettled([
                fetchAPI(`/predictions/history/${encodedName}?limit=30`),
                fetchAPI(`/evaluations/${encodedName}`),
                fetchAPI(`/episodes/station/${encodedName}`)
            ]);

        let history = null;
        let evaluation = null;
        let episodes = null;

        if (historyResult.status === "fulfilled") {
            history = historyResult.value;
            updateHistory(history);
        } else {
            clearHistory();
            console.error("History error:", historyResult.reason);
        }

        if (evaluationResult.status === "fulfilled") {
            evaluation = evaluationResult.value;
            updateEvaluation(evaluation);
        } else {
            clearEvaluation();
            console.error("Evaluation error:", evaluationResult.reason);
        }

        if (episodeResult.status === "fulfilled") {
            episodes = episodeResult.value;
            updateEpisodes(episodes);
        } else {
            updateEpisodes([]);
            console.error("Episode error:", episodeResult.reason);
        }

        document.getElementById("stationInfo").textContent =
            `Monitoring station: ${stationName}`;

        showStatus("Station details updated successfully.");

    } catch (error) {
        console.error("Station details error:", error);
        showStatus("Unable to load station details.");
    }
}

// ------------------------------
// Prediction history and chart
// ------------------------------

function updateHistory(data) {
    const records = data.records || [];

    document.getElementById("recordCount").textContent =
        data.total_records ?? records.length;

    if (records.length === 0) {
        clearHistory();
        return;
    }

    const latest = records[records.length - 1];

    document.getElementById("actualValue").textContent =
        formatNumber(latest.actual_pm25);

    document.getElementById("predictedValue").textContent =
        formatNumber(latest.predicted_pm25);

    document.getElementById("errorValue").textContent =
        formatNumber(latest.absolute_error);

    document.getElementById("lastUpdated").textContent =
        `Latest record: ${formatDate(latest.timestamp)}`;

    const labels = records.map(record => formatDate(record.timestamp));

    const actualValues = records.map(record =>
        Number(record.actual_pm25)
    );

    const predictedValues = records.map(record =>
        Number(record.predicted_pm25)
    );

    const ctx = document.getElementById("stationChart").getContext("2d");

    if (stationChart) {
        stationChart.destroy();
    }

    stationChart = new Chart(ctx, {
        type: "line",
        data: {
            labels,
            datasets: [
                {
                    label: "Actual PM2.5",
                    data: actualValues,
                    borderColor: "#2563eb",
                    backgroundColor: "rgba(37, 99, 235, 0.1)",
                    borderWidth: 2,
                    tension: 0.3
                },
                {
                    label: "Predicted PM2.5",
                    data: predictedValues,
                    borderColor: "#f97316",
                    backgroundColor: "rgba(249, 115, 22, 0.1)",
                    borderWidth: 2,
                    tension: 0.3
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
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
                        text: "PM2.5 (µg/m³)"
                    }
                },
                x: {
                    title: {
                        display: true,
                        text: "Date and Time"
                    }
                }
            }
        }
    });
}

function clearHistory() {
    document.getElementById("actualValue").textContent = "--";
    document.getElementById("predictedValue").textContent = "--";
    document.getElementById("errorValue").textContent = "--";
    document.getElementById("recordCount").textContent = "0";
    document.getElementById("lastUpdated").textContent = "No prediction history available.";

    if (stationChart) {
        stationChart.destroy();
        stationChart = null;
    }
}

// ------------------------------
// Station evaluation metrics
// ------------------------------

function updateEvaluation(data) {
    const results = data.results || [];
    const evaluation = results[0];

    if (!evaluation) {
        clearEvaluation();
        return;
    }

    document.getElementById("evaluationActual").textContent =
        formatNumber(evaluation.actual_pm25);

    document.getElementById("evaluationPredicted").textContent =
        formatNumber(evaluation.predicted_pm25);

    document.getElementById("evaluationError").textContent =
        formatNumber(evaluation.absolute_error);

    document.getElementById("evaluationTime").textContent =
        formatDate(evaluation.observed_at);

    document.getElementById("evaluationModel").textContent =
        evaluation.model_name || "--";
}
function clearEvaluation() {
    document.getElementById("evaluationActual").textContent = "--";
    document.getElementById("evaluationPredicted").textContent = "--";
    document.getElementById("evaluationError").textContent = "--";
    document.getElementById("evaluationTime").textContent = "--";
    document.getElementById("evaluationModel").textContent = "--";
}

// ------------------------------
// Pollution episodes
// ------------------------------

function updateEpisodes(data) {
    const container = document.getElementById("episodeList");

    let episodes = Array.isArray(data)
        ? data
        : (data.episodes || data.records || data.results || []);

    container.innerHTML = "";

    if (episodes.length === 0) {
        container.textContent = "No pollution episodes available for this station.";
        return;
    }

    episodes.slice(0, 10).forEach(episode => {
        const item = document.createElement("div");

        const severity =
            episode.severity || episode.level || "Unspecified";

        const timestamp =
            episode.timestamp ||
            episode.start_time ||
            episode.detected_at ||
            "Date unavailable";

        const value =
            episode.actual_pm25 ??
            episode.pm25 ??
            episode.observed_value ??
            episode.observed_pm25 ??
            "N/A";

        item.style.padding = "12px";
        item.style.marginBottom = "10px";
        item.style.border = "1px solid #ddd";
        item.style.borderRadius = "8px";

        const heading = document.createElement("strong");
        heading.textContent = `${severity} Episode`;

        const details = document.createElement("p");
        details.textContent =
            `Date: ${formatDate(timestamp)} | PM2.5: ${value}`;

        item.appendChild(heading);
        item.appendChild(details);
        container.appendChild(item);
    });
}

// ------------------------------
// Helper functions
// ------------------------------

function formatNumber(value) {
    if (value === null || value === undefined || value === "") {
        return "--";
    }

    const number = Number(value);

    return Number.isFinite(number) ? number.toFixed(2) : "--";
}

function formatDate(value) {
    if (!value) return "Date unavailable";

    const date = new Date(value);

    if (Number.isNaN(date.getTime())) {
        return String(value);
    }

    return date.toLocaleString();
}

function showStatus(message) {
    document.getElementById("statusMessage").textContent = message;
}
