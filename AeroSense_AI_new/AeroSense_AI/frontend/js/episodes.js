
const API_BASE = "http://127.0.0.1:8000/api";

let allEpisodes = [];
let filteredEpisodes = [];
let currentPage = 1;
const episodesPerPage = 50;

let severityChart = null;
let stationChart = null;
document.addEventListener("DOMContentLoaded", () => {
    loadEpisodeData();

    document.getElementById("filterButton").addEventListener("click", applyFilters);

    document.getElementById("resetButton").addEventListener("click", () => {
        document.getElementById("stationFilter").value = "all";
        document.getElementById("severityFilter").value = "all";
        renderEpisodes(allEpisodes);
    });

    document.getElementById("refreshButton").addEventListener("click", loadEpisodeData);
    // Pagination button events
document.getElementById("prevPageButton").addEventListener("click", () => {
    if (currentPage > 1) {
        currentPage--;
        renderTable(filteredEpisodes);
    }
});

document.getElementById("nextPageButton").addEventListener("click", () => {
    const totalPages = Math.ceil(filteredEpisodes.length / episodesPerPage);

    if (currentPage < totalPages) {
        currentPage++;
        renderTable(filteredEpisodes);
    }
});
});

// ----------------------------------
// API HELPER
// ----------------------------------

async function fetchAPI(endpoint) {
    const response = await fetch(`${API_BASE}${endpoint}`);

    if (!response.ok) {
        throw new Error(`API error: ${response.status}`);
    }

    return await response.json();
}

// ----------------------------------
// LOAD DATA
// ----------------------------------

async function loadEpisodeData() {
    showStatus("Loading pollution episode data...");

    try {
        const results = await Promise.all([
            fetchAPI("/episodes"),
            fetchAPI("/episodes/summary"),
            fetchAPI("/stations")
        ]);

        const episodeData = results[0];
        const summaryData = results[1];
        const stationData = results[2];

        allEpisodes = extractEpisodes(episodeData);

        updateSummary(summaryData, allEpisodes);
        populateStationFilter(stationData);

        renderEpisodes(allEpisodes);

        showStatus("Pollution episode data loaded successfully.");

    } catch (error) {
        console.error("Episode loading error:", error);
        showStatus("Unable to load episode data. Check the backend and API response.");
        document.getElementById("episodeTableBody").innerHTML =
            '<tr><td colspan="4">Unable to load episodes.</td></tr>';
    }
}

// ----------------------------------
// NORMALIZE API RESPONSE
// ----------------------------------

function extractEpisodes(data) {
    if (Array.isArray(data)) return data;

    return data.episodes ||
           data.records ||
           data.results ||
           data.items ||
           [];
}

function getStationName(episode) {
    return episode.station_name ||
           episode.station ||
           episode.name ||
           "Unknown";
}

function getSeverity(episode) {
    const value = episode.severity ||
                  episode.level ||
                  episode.anomaly_level ||
                  "Unknown";

    const normalized = String(value).toLowerCase();

    if (normalized.includes("high")) return "High";
    if (normalized.includes("moderate")) return "Moderate";

    return value;
}

function getTimestamp(episode) {
    return episode.timestamp ||
           episode.start_time ||
           episode.detected_at ||
           episode.date ||
           "Date unavailable";
}

function getPollutionValue(episode) {
    return episode.observed_pm25 ??
           episode.actual_pm25 ??
           episode.pm25 ??
           episode.observed_value ??
           episode.pollution_value ??
           episode.value ??
           null;
}
// ----------------------------------
// SUMMARY CARDS
// ----------------------------------

function updateSummary(data, episodes) {
    const total =
        data.total_episodes ??
        data.total ??
        episodes.length;

    const high =
        data.high_episodes ??
        data.high_severity ??
        episodes.filter(e => getSeverity(e) === "High").length;

    const moderate =
        data.moderate_episodes ??
        data.moderate_severity ??
        episodes.filter(e => getSeverity(e) === "Moderate").length;

    const stations =
        data.total_stations ??
        data.stations_monitored ??
        new Set(episodes.map(getStationName)).size;

    document.getElementById("totalEpisodes").textContent = total;
    document.getElementById("highEpisodes").textContent = high;
    document.getElementById("moderateEpisodes").textContent = moderate;
    document.getElementById("stationCount").textContent = stations;
}

// ----------------------------------
// STATION FILTER
// ----------------------------------

function populateStationFilter(data) {
    const dropdown = document.getElementById("stationFilter");
    const stations = Array.isArray(data)
        ? data
        : (data.stations || []);

    dropdown.innerHTML = '<option value="all">All Stations</option>';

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

// ----------------------------------
// FILTER EPISODES
// ----------------------------------

function applyFilters() {
    const selectedStation =
        document.getElementById("stationFilter").value;

    const selectedSeverity =
        document.getElementById("severityFilter").value;

    const filtered = allEpisodes.filter(episode => {
        const stationMatch =
            selectedStation === "all" ||
            getStationName(episode) === selectedStation;

        const severityMatch =
            selectedSeverity === "all" ||
            getSeverity(episode) === selectedSeverity;

        return stationMatch && severityMatch;
    });

    renderEpisodes(filtered);
}

// ----------------------------------
// RENDER TABLE AND CHARTS
// ----------------------------------

function renderEpisodes(episodes) {
    filteredEpisodes = episodes;
    currentPage = 1;

    renderTable(filteredEpisodes);
    renderSeverityChart(filteredEpisodes);
    renderStationChart(filteredEpisodes);
}

function renderTable(episodes) {
    const tbody = document.getElementById("episodeTableBody");
    const pageInfo = document.getElementById("pageInfo");
    const prevButton = document.getElementById("prevPageButton");
    const nextButton = document.getElementById("nextPageButton");

    tbody.innerHTML = "";

    const totalPages = Math.max(
        1,
        Math.ceil(episodes.length / episodesPerPage)
    );

    if (currentPage > totalPages) {
        currentPage = totalPages;
    }

    if (episodes.length === 0) {
        tbody.innerHTML =
            '<tr><td colspan="8">No matching pollution episodes found.</td></tr>';

        pageInfo.textContent = "Page 1 of 1";
        prevButton.disabled = true;
        nextButton.disabled = true;
        return;
    }

    const startIndex = (currentPage - 1) * episodesPerPage;
    const endIndex = startIndex + episodesPerPage;

    const currentEpisodes = episodes.slice(startIndex, endIndex);

    currentEpisodes.forEach(episode => {
        const row = document.createElement("tr");

        const values = [
            getStationName(episode),
            formatDate(episode.start_time || getTimestamp(episode)),
            formatDate(episode.end_time),
            episode.episode_type || "N/A",
            getSeverity(episode),
            formatNumber(episode.observed_pm25),
            formatNumber(episode.predicted_pm25),
            formatNumber(episode.residual)
        ];

        values.forEach(value => {
            const cell = document.createElement("td");
            cell.textContent = value;
            row.appendChild(cell);
        });

        tbody.appendChild(row);
    });

    pageInfo.textContent =
        `Page ${currentPage} of ${totalPages} (${episodes.length} episodes)`;

    prevButton.disabled = currentPage === 1;
    nextButton.disabled = currentPage === totalPages;
}

// ----------------------------------
// SEVERITY DOUGHNUT CHART
// ----------------------------------

function renderSeverityChart(episodes) {
    const high = episodes.filter(
        e => getSeverity(e) === "High"
    ).length;

    const moderate = episodes.filter(
        e => getSeverity(e) === "Moderate"
    ).length;

    const ctx = document.getElementById("severityChart");

    if (severityChart) severityChart.destroy();

    severityChart = new Chart(ctx, {
        type: "doughnut",
        data: {
            labels: ["High", "Moderate"],
            datasets: [{
                data: [high, moderate],
                backgroundColor: ["#ef4444", "#f59e0b"],
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            plugins: {
                legend: {
                    position: "bottom"
                }
            }
        }
    });
}

// ----------------------------------
// STATION-WISE BAR CHART
// ----------------------------------

function renderStationChart(episodes) {
    const counts = {};

    episodes.forEach(episode => {
        const station = getStationName(episode);
        counts[station] = (counts[station] || 0) + 1;
    });

    const ctx = document.getElementById("stationChart");

    if (stationChart) stationChart.destroy();

    stationChart = new Chart(ctx, {
        type: "bar",
        data: {
            labels: Object.keys(counts),
            datasets: [{
                label: "Detected Episodes",
                data: Object.values(counts),
                backgroundColor: "#2563eb"
            }]
        },
        options: {
            responsive: true,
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
                        text: "Number of Episodes"
                    }
                }
            }
        }
    });
}

// ----------------------------------
// HELPER FUNCTIONS
// ----------------------------------

function formatNumber(value) {
    if (value === null || value === undefined || value === "") {
        return "N/A";
    }

    const number = Number(value);

    return Number.isFinite(number) ? number.toFixed(2) : String(value);
}

function formatDate(value) {
    if (!value || value === "Date unavailable") {
        return "Date unavailable";
    }

    const date = new Date(value);

    return Number.isNaN(date.getTime())
        ? String(value)
        : date.toLocaleString();
}

function showStatus(message) {
    document.getElementById("statusMessage").textContent = message;
}
