const API_BASE = "http://127.0.0.1:8000/api";

const advisoryData = {
    Low: "Air quality is relatively good. Continue normal outdoor activities.",
    Moderate: "Sensitive individuals should consider reducing prolonged outdoor activity.",
    High: "Consider limiting prolonged outdoor activity. Keep windows closed when pollution is high.",
    Severe: "Avoid prolonged outdoor exertion. Follow local public-health guidance."
};

function getLevel(value) {
    if (value <= 12) return "Low";
    if (value <= 35) return "Moderate";
    if (value <= 55) return "High";
    return "Severe";
}

function showAdvisory(station, level, value, timestamp) {
    const target = document.getElementById("humanAdvisory");

    if (!target) return;

    target.innerHTML = `
        <h3>${level} Pollution Level</h3>

        <p><strong>Monitoring Station:</strong> ${station}</p>

        <p>${advisoryData[level]}</p>

        <p><strong>Latest Historical PM2.5:</strong>
        ${value.toFixed(2)} µg/m³</p>

        <p><strong>Recorded At:</strong> ${timestamp}</p>

        <small>
            Assessment based on historical observations.
            This is not a live pollution measurement.
        </small>
    `;
}async function loadAdvisory() {
    const stationSelect = document.getElementById("stationSelect");
    const status = document.getElementById("statusMessage");

    try {
        const response = await fetch(`${API_BASE}/stations`);
        if (!response.ok) throw new Error("Could not load stations");

        const result = await response.json();
        const stations = Array.isArray(result)
            ? result
            : result.stations || [];

        stationSelect.innerHTML = stations.map(station => {
            const name = typeof station === "string"
                ? station
                : station.station_name || station.name;

            return `<option value="${name}">${name}</option>`;
        }).join("");

        await updateAdvisory();
    } catch (error) {
        if (status) status.textContent = error.message;
    }
}

async function updateAdvisory() {
    const station = document.getElementById("stationSelect").value;
    const status = document.getElementById("statusMessage");

    if (!station) return;

    try {
        const response = await fetch(
            `${API_BASE}/predictions/history/${encodeURIComponent(station)}?limit=1`
        );

        if (!response.ok) {
            throw new Error("Could not load pollution data");
        }

        const result = await response.json();
        const records = result.records || result.results || result;

        if (!Array.isArray(records) || records.length === 0) {
            throw new Error("No readings available for this station");
        }

        const latest = records[records.length - 1];
        const value = Number(
            latest.actual_pm25 ?? latest.pm25 ?? latest.value
        );

        if (!Number.isFinite(value)) {
            throw new Error("PM2.5 reading is unavailable");
        }

        const level = getLevel(value);

        showAdvisory(station, level, value, latest.timestamp);

        if (status) {
            status.textContent = `Advisory updated for ${station}`;
        }
    } catch (error) {
        if (status) status.textContent = error.message;
    }
}

document.addEventListener("DOMContentLoaded", () => {
    const select = document.getElementById("stationSelect");
    const refresh = document.getElementById("refreshButton");

    if (select) select.addEventListener("change", updateAdvisory);
    if (refresh) refresh.addEventListener("click", updateAdvisory);

    loadAdvisory();
});
