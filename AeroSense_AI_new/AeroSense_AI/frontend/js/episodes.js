
const API_BASE = "http://127.0.0.1:8000/api";

let allEpisodes = [];
let filteredEpisodes = [];
let currentPage = 1;
let selectedEpisodeId = null;
const episodesPerPage = 50;

let severityChart = null;
let stationChart = null;
document.addEventListener("DOMContentLoaded", () => {
    loadEpisodeData();
    document.getElementById("closeEpisodeDetailsButton")
    .addEventListener("click", closeEpisodeDetails);

    document.getElementById("filterButton")
        .addEventListener("click", applyFilters);

    document.getElementById("resetButton")
        .addEventListener("click", () => {
            document.getElementById("stationFilter").value = "all";
            document.getElementById("severityFilter").value = "all";
            renderEpisodes(allEpisodes);
        });

    document.getElementById("saveAssessmentButton")
        .addEventListener("click", saveAssessment);

    document.getElementById("cancelAssessmentButton")
        .addEventListener("click", closeAssessmentForm);

    document.getElementById("refreshButton")
        .addEventListener("click", loadEpisodeData);
    // Assessment history
loadAssessmentHistory();

document.getElementById("refreshAssessmentHistoryButton")
    .addEventListener("click", loadAssessmentHistory);

    // Pagination button events
    document.getElementById("prevPageButton")
        .addEventListener("click", () => {
            if (currentPage > 1) {
                currentPage--;
                renderTable(filteredEpisodes);
            }
        });

    document.getElementById("nextPageButton")
        .addEventListener("click", () => {
            const totalPages = Math.ceil(
                filteredEpisodes.length / episodesPerPage
            );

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
const actionCell = document.createElement("td");
        const detailsButton = document.createElement("button");

detailsButton.textContent = "View Details";

detailsButton.addEventListener("click", () => {
    openEpisodeDetails(episode);
});

actionCell.appendChild(detailsButton);
        
        
        row.appendChild(actionCell);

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
async function loadAssessmentHistory() {
    const tbody = document.getElementById("assessmentHistoryBody");
    const message = document.getElementById("assessmentHistoryMessage");

    tbody.innerHTML = '<tr><td colspan="6">Loading assessments...</td></tr>';
    message.textContent = "Loading saved assessments...";

    try {
        const data = await fetchAPI("/assessments");
        const assessments = data.results || [];

        tbody.innerHTML = "";

        if (assessments.length === 0) {
            tbody.innerHTML =
                '<tr><td colspan="6">No assessments have been saved yet.</td></tr>';

            message.textContent = "Total saved assessments: 0";
            return;
        }

        assessments.forEach(assessment => {
            const row = document.createElement("tr");

            const values = [
                assessment.episode_id,
                assessment.station || "Unknown",
                assessment.severity || "Unknown",
                assessment.status || "Pending",
                assessment.updated_at
                    ? formatDate(assessment.updated_at)
                    : "Not available"
            ];

            values.forEach(value => {
                const cell = document.createElement("td");
                cell.textContent = value;
                row.appendChild(cell);
            });

            const actionCell = document.createElement("td");
            const button = document.createElement("button");

            button.textContent = "Open / Update";

            button.addEventListener("click", () => {
    const episode = allEpisodes.find(
        item => String(item.id) === String(assessment.episode_id)
    ) || {
        id: assessment.episode_id,
        station_name: assessment.station,
        severity: assessment.severity
    };

    openAssessmentForm(episode);
});

            actionCell.appendChild(button);
            row.appendChild(actionCell);

            tbody.appendChild(row);
        });

        message.textContent =
            `Total saved assessments: ${assessments.length}`;

    } catch (error) {
        console.error("Assessment history error:", error);

        tbody.innerHTML =
            '<tr><td colspan="6">Unable to load assessment history.</td></tr>';

        message.textContent = "Check the backend connection.";
    }
}
// ----------------------------------
// EPISODE ASSESSMENT
// ----------------------------------

async function openAssessmentForm(episode) {
    if (!episode.id) {
        showStatus("Episode ID is missing. Check the backend API.");
        return;
    }

    selectedEpisodeId = episode.id;

    const section = document.getElementById("assessmentSection");

    document.getElementById("selectedEpisodeInfo").textContent =
        `Station: ${getStationName(episode)} | ` +
        `Severity: ${getSeverity(episode)} | ` +
        `Episode ID: ${episode.id}`;

    document.getElementById("assessmentStatus").value = "Pending";
    document.getElementById("officerObservations").value = "";
    document.getElementById("recommendedAction").value = "";
    document.getElementById("assessmentStatusMessage").textContent =
        "Loading assessment...";

    section.style.display = "block";
    section.scrollIntoView({ behavior: "smooth" });

    try {
        const result = await fetchAPI(
            `/episodes/${episode.id}/assessment`
        );

        if (result && result.episode_id) {
    document.getElementById("assessmentStatus").value =
        result.status;

    document.getElementById("officerObservations").value =
        result.officer_observations || "";

    document.getElementById("recommendedAction").value =
        result.recommended_action || "";

    document.getElementById("assessmentStatusMessage").textContent =
        "Existing assessment loaded. You can update it.";
} else {
    document.getElementById("assessmentStatus").value = "Pending";
    document.getElementById("officerObservations").value = "";
    document.getElementById("recommendedAction").value = "";

    document.getElementById("assessmentStatusMessage").textContent =
        "No assessment saved yet. Complete the form below.";
        }

    } catch (error) {
        console.error("Assessment loading error:", error);

        document.getElementById("assessmentStatusMessage").textContent =
            "Unable to load assessment. Check the backend.";
    }
}


async function saveAssessment() {
    if (!selectedEpisodeId) {
        return;
    }

    const status = document.getElementById("assessmentStatus").value;
    const observations =
        document.getElementById("officerObservations").value.trim();

    const action =
        document.getElementById("recommendedAction").value.trim();

    if (!observations && !action) {
        document.getElementById("assessmentStatusMessage").textContent =
            "Please enter observations or a recommended action.";
        return;
    }

    const button = document.getElementById("saveAssessmentButton");
    button.disabled = true;

    try {
        const response = await fetch(
            `${API_BASE}/episodes/${selectedEpisodeId}/assessment`,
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
            throw new Error(result.detail || "Unable to save assessment.");
        }

        document.getElementById("assessmentStatusMessage").textContent =
            "Assessment saved successfully.";

        showStatus("Episode assessment saved successfully.");
await loadAssessmentHistory();

    } catch (error) {
        console.error("Assessment saving error:", error);

        document.getElementById("assessmentStatusMessage").textContent =
            error.message;

    } finally {
        button.disabled = false;
    }
}


function closeAssessmentForm() {
    document.getElementById("assessmentSection").style.display = "none";
    selectedEpisodeId = null;
}
async function openEpisodeDetails(episode) {
    const section = document.getElementById("episodeDetailsSection");
    const subtitle = document.getElementById("episodeDetailsSubtitle");
    const content = document.getElementById("episodeDetailsContent");
    const summary = document.getElementById("episodeAssessmentSummary");

    subtitle.textContent =
        `Episode #${episode.id} | ${getStationName(episode)}`;

    const details = [
        ["Episode ID", episode.id],
        ["Station", getStationName(episode)],
        ["Start Time", formatDate(episode.start_time)],
        ["End Time", formatDate(episode.end_time)],
        ["Episode Type", episode.episode_type || "N/A"],
        ["Severity", getSeverity(episode)],
        ["Observed PM2.5 (µg/m³)", formatNumber(episode.observed_pm25)],
        ["Predicted PM2.5 (µg/m³)", formatNumber(episode.predicted_pm25)],
        ["Residual", formatNumber(episode.residual)],
        ["Description", episode.description || "No description available."]
    ];

    content.replaceChildren();

    const table = document.createElement("table");

    details.forEach(([label, value]) => {
        const row = document.createElement("tr");
        const heading = document.createElement("th");
        const data = document.createElement("td");

        heading.textContent = label;
        data.textContent = value ?? "N/A";

        row.appendChild(heading);
        row.appendChild(data);
        table.appendChild(row);
    });

    content.appendChild(table);

    section.style.display = "block";
    section.scrollIntoView({ behavior: "smooth" });

    summary.textContent = "Loading assessment information...";

    try {
        const assessment = await fetchAPI(
            `/episodes/${episode.id}/assessment`
        );

        summary.replaceChildren();

        const hasAssessment =
            assessment && assessment.episode_id;

        const assessmentDetails = hasAssessment
            ? [
                ["Status", assessment.status || "Pending"],
                ["Officer Observations", assessment.officer_observations || "Not recorded"],
                ["Recommended Action", assessment.recommended_action || "Not recorded"]
            ]
            : [];

        if (hasAssessment) {
            assessmentDetails.forEach(([label, value]) => {
                const paragraph = document.createElement("p");
                const strong = document.createElement("strong");

                strong.textContent = `${label}: `;
                paragraph.appendChild(strong);
                paragraph.appendChild(document.createTextNode(value));

                summary.appendChild(paragraph);
            });
        } else {
            summary.textContent = "No assessment recorded yet.";
        }

        const assessmentButton = document.createElement("button");

        assessmentButton.type = "button";
        assessmentButton.textContent = hasAssessment
            ? "Update Assessment"
            : "Add Assessment";

        assessmentButton.addEventListener("click", () => {
            openAssessmentForm(episode);
        });

        summary.appendChild(assessmentButton);

    } catch (error) {
        console.error("Assessment summary error:", error);

        summary.textContent =
            "Unable to load assessment information. You can still open the assessment form.";

        const assessmentButton = document.createElement("button");

        assessmentButton.type = "button";
        assessmentButton.textContent = "Open Assessment Form";

        assessmentButton.addEventListener("click", () => {
            openAssessmentForm(episode);
        });

        summary.appendChild(assessmentButton);
    }
}

function closeEpisodeDetails() {
    document.getElementById("episodeDetailsSection").style.display = "none";
}