
// ============================================
// AEROSENSE AI - SMART POLLUTION ALERTS
// ============================================

const API_BASE = "http://127.0.0.1:8000/api";

let alertHistory = [];

// ============================================
// POLLUTION LEVEL CLASSIFICATION
// Demonstration categories, not official AQI levels
// ============================================

function classifyPollution(value) {
    if (value <= 12) {
        return {
            level: "Low",
            message: "PM2.5 reading is relatively low. Continue normal activities."
        };
    }

    if (value <= 35) {
        return {
            level: "Moderate",
            message: "Air pollution is moderate. Sensitive individuals may consider reducing prolonged outdoor activity."
        };
    }

    if (value <= 55) {
        return {
            level: "High",
            message: "Elevated PM2.5 reading detected. Consider limiting prolonged outdoor exertion."
        };
    }

    return {
        level: "Severe",
        message: "Very elevated PM2.5 reading detected. Follow local public-health guidance and reduce outdoor exposure."
    };
}

// ============================================
// FETCH API
// ============================================

async function fetchAPI(endpoint) {
    const response = await fetch(`${API_BASE}${endpoint}`);

    if (!response.ok) {
        throw new Error(`API error: ${response.status}`);
    }

    return await response.json();
}

// ============================================
// ============================================
// SAVE LATEST HIGH / SEVERE POLLUTION ALERT
// ============================================

async function saveLatestPollutionAlert(station, records) {
    const summary = {
        saved: 0,
        existing: 0,
        failed: 0
    };

    for (const record of records) {
        const value = Number(
            record.actual_pm25 ??
            record.pm25 ??
            record.value
        );

        if (!Number.isFinite(value)) {
            continue;
        }

        const classification = classifyPollution(value);

        if (!["High", "Severe"].includes(classification.level)) {
            continue;
        }

        const observedAt = record.observed_at || record.timestamp;

        if (!observedAt) {
            summary.failed++;
            continue;
        }

        try {
            const response = await fetch(`${API_BASE}/alerts/save`, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    station_name: station,
                    observed_at: observedAt,
                    pm25: value,
                    severity: classification.level,
                    message: classification.message
                })
            });

            if (!response.ok) {
                throw new Error(`HTTP ${response.status}`);
            }

            const result = await response.json();

            if (result.saved) {
                summary.saved++;
            } else {
                summary.existing++;
            }

        } catch (error) {
            console.error("Unable to save historical alert:", error);
            summary.failed++;
        }
    }

    return summary;
}
// GET STATION NAME
// ============================================

function getStationName(station) {
    if (typeof station === "string") return station;

    return station.station_name || station.name || "";
}

// ============================================
// LOAD STATIONS
// ============================================

async function loadStations() {
    const select = document.getElementById("stationSelect");

    try {
        const result = await fetchAPI("/stations");

        const stations = Array.isArray(result)
            ? result
            : result.stations || [];

        select.innerHTML = "";

        stations.forEach(station => {
            const name = getStationName(station);

            if (!name) return;

            const option = document.createElement("option");
            option.value = name;
            option.textContent = name;

            select.appendChild(option);
        });

        if (stations.length === 0) {
            throw new Error("No monitoring stations found.");
        }

        await loadAlerts();

    } catch (error) {
        document.getElementById("statusMessage").textContent =
            "Unable to load stations: " + error.message;
    }
}

// ============================================
// LOAD SELECTED STATION READINGS
// ============================================

async function loadAlerts() {
    const station = document.getElementById("stationSelect").value;
    const status = document.getElementById("statusMessage");

    if (!station) return;

    status.textContent = "Loading latest pollution readings...";

    try {
        const result = await fetchAPI(
            `/predictions/history/${encodeURIComponent(station)}?limit=30`
        );

        const records = Array.isArray(result)
            ? result
            : result.records || result.results || [];

        if (!records.length) {
            throw new Error("No historical readings available.");
        }

        alertHistory = records;

        displayCurrentAlert(station, records);
        displayAlertHistory(records);
        const saveResult = await saveLatestPollutionAlert(station, records);

        await loadSavedAlerts(station);

        status.textContent =
            `Historical alerts processed for ${station}: ` +
            `${saveResult.saved} newly saved, ` +
            `${saveResult.existing} already recorded, ` +
            `${saveResult.failed} failed.`;

    } catch (error) {
        status.textContent = "Unable to load alerts: " + error.message;

        document.getElementById("alertResult").innerHTML =
            `<p>${error.message}</p>`;

        document.getElementById("alertTableBody").innerHTML =
            `<tr><td colspan="3">No readings available</td></tr>`;
    }
}

// ============================================
// ============================================
// LOAD SAVED ALERTS FROM MYSQL
// ============================================

async function loadSavedAlerts(station) {
    const tableBody = document.getElementById("savedAlertsTableBody");

    try {
        const result = await fetchAPI(
            `/alerts?station_name=${encodeURIComponent(station)}`
        );

        const alerts = result.results || [];

        tableBody.innerHTML = "";

        if (alerts.length === 0) {
            const row = document.createElement("tr");
            const cell = document.createElement("td");

            cell.colSpan = 6;
            cell.textContent = "No saved pollution alerts for this station.";

            row.appendChild(cell);
            tableBody.appendChild(row);
            return;
        }

        alerts.forEach(alert => {
            const row = document.createElement("tr");

            const emailStatus = Number(alert.email_sent) === 1
                ? "Sent"
                : "Not sent (not configured)";

            const smsStatus = Number(alert.sms_sent) === 1
                ? "Sent"
                : "Not sent (not configured)";

            const values = [
                alert.observed_at || "Not available",
                alert.station || "Not available",
                Number(alert.pm25).toFixed(2),
                alert.severity || "Not available",
                emailStatus,
                smsStatus
            ];

            values.forEach(value => {
                const cell = document.createElement("td");
                cell.textContent = String(value);
                row.appendChild(cell);
            });

            tableBody.appendChild(row);
        });

    } catch (error) {
        tableBody.innerHTML = "";

        const row = document.createElement("tr");
        const cell = document.createElement("td");

        cell.colSpan = 6;
        cell.textContent = "Unable to retrieve saved alerts: " + error.message;

        row.appendChild(cell);
        tableBody.appendChild(row);
    }
}
// DISPLAY CURRENT ALERT
// ============================================

function displayCurrentAlert(station, records) {
    const latest = records[records.length - 1];

    const value = Number(
        latest.actual_pm25 ??
        latest.pm25 ??
        latest.value
    );

    if (!Number.isFinite(value)) {
        throw new Error("Latest PM2.5 value is unavailable.");
    }

    const classification = classifyPollution(value);

    document.getElementById("pmValue").textContent =
        value.toFixed(2);

    document.getElementById("pollutionLevel").textContent =
        classification.level;

    document.getElementById("stationName").textContent =
        station;

    document.getElementById("alertResult").innerHTML = `
        <div class="alert-level">
            ${classification.level} Pollution Alert
        </div>

        <p>${classification.message}</p>

        <p><strong>Station:</strong> ${station}</p>

        <p><strong>Latest Historical PM2.5:</strong> ${value.toFixed(2)} µg/m³</p>

        <p><strong>Recorded at:</strong>
            ${latest.observed_at || latest.timestamp || "Not available"}
        </p>
    `;
}

// ============================================
// DISPLAY RECENT ALERT HISTORY
// ============================================

function displayAlertHistory(records) {
    const tableBody = document.getElementById("alertTableBody");

    tableBody.innerHTML = "";

    [...records].reverse().forEach(record => {
        const value = Number(
            record.actual_pm25 ??
            record.pm25 ??
            record.value
        );

        if (!Number.isFinite(value)) return;

        const classification = classifyPollution(value);

        const row = document.createElement("tr");

        const timestamp = record.observed_at ||
            record.timestamp ||
            "Not available";

        [timestamp, value.toFixed(2), classification.level]
            .forEach(text => {
                const cell = document.createElement("td");
                cell.textContent = text;
                row.appendChild(cell);
            });

        tableBody.appendChild(row);
    });

    if (!tableBody.children.length) {
        tableBody.innerHTML =
            `<tr><td colspan="3">No valid readings found.</td></tr>`;
    }
}

// ============================================
// INITIALIZE
// ============================================

document.addEventListener("DOMContentLoaded", () => {
    const stationSelect = document.getElementById("stationSelect");
    const refreshButton = document.getElementById("refreshButton");

    stationSelect.addEventListener("change", loadAlerts);
    refreshButton.addEventListener("click", loadAlerts);

    loadStations();
});




