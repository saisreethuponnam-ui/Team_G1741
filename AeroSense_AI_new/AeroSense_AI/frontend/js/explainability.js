const API_BASE = "http://127.0.0.1:8000/api";

let globalChart = null;
let importanceChart = null;
let localChart = null;

const horizonSelect = document.getElementById("horizonSelect");
const caseSelect = document.getElementById("caseSelect");
const localStation = document.getElementById("localStation");
const localButton = document.getElementById("localButton");
const statusMessage = document.getElementById("statusMessage");

function showStatus(message, isError = false) {
    statusMessage.textContent = message;
    statusMessage.style.color = isError ? "red" : "green";
}

async function fetchAPI(endpoint) {
    const response = await fetch(`${API_BASE}${endpoint}`);

    if (!response.ok) {
        throw new Error(`API request failed (${response.status})`);
    }

    return response.json();
}

function destroyChart(chart) {
    if (chart) chart.destroy();
}

async function loadGlobalExplanation(horizon) {
    const data = await fetchAPI(`/explainability/global/${horizon}`);
    const features = data.features || [];

    if (!features.length) {
        throw new Error("No global SHAP results available.");
    }

    const sorted = [...features]
        .sort((a, b) =>
            Number(b.mean_absolute_shap) - Number(a.mean_absolute_shap)
        )
        .slice(0, 15);

    const labels = sorted.map(item => item.feature);
    const values = sorted.map(item =>
        Number(item.mean_absolute_shap)
    );

    destroyChart(globalChart);

    globalChart = new Chart(
        document.getElementById("globalShapChart"),
        {
            type: "bar",
            data: {
                labels,
                datasets: [{
                    label: "Mean Absolute SHAP",
                    data: values
                }]
            },
            options: {
                indexAxis: "y",
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false }
                },
                scales: {
                    x: {
                        beginAtZero: true,
                        title: {
                            display: true,
                            text: "Mean Absolute SHAP Value"
                        }
                    }
                }
            }
        }
    );

    document.getElementById("globalTableBody").innerHTML =
        sorted.map(item => `
            <tr>
                <td>${item.feature}</td>
                <td>${Number(item.mean_absolute_shap).toFixed(4)}</td>
            </tr>
        `).join("");
}

async function loadFeatureImportance(horizon) {
    const data = await fetchAPI(`/explainability/importance/${horizon}`);
    const groups = data.groups || [];

    if (!groups.length) {
        throw new Error("No feature importance results available.");
    }

    const sorted = [...groups].sort((a, b) =>
        Number(b.mae_increase) - Number(a.mae_increase)
    );

    const labels = sorted.map(item => item.group);
    const values = sorted.map(item => Number(item.mae_increase));

    destroyChart(importanceChart);

    importanceChart = new Chart(
        document.getElementById("importanceChart"),
        {
            type: "bar",
            data: {
                labels,
                datasets: [{
                    label: "MAE Increase",
                    data: values
                }]
            },
            options: {
                indexAxis: "y",
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false }
                },
                scales: {
                    x: {
                        beginAtZero: true,
                        title: {
                            display: true,
                            text: "Increase in MAE"
                        }
                    }
                }
            }
        }
    );

    document.getElementById("importanceTableBody").innerHTML =
        sorted.map(item => `
            <tr>
                <td>${item.group}</td>
                <td>${Number(item.mae_increase).toFixed(4)}</td>
                <td>${Number(item.increase_percentage).toFixed(2)}%</td>
            </tr>
        `).join("");
}

async function loadCases(horizon) {
    const data = await fetchAPI(`/explainability/cases/${horizon}`);
    const cases = data.cases || [];

    caseSelect.innerHTML = "";

    if (!cases.length) {
        caseSelect.innerHTML =
            `<option value="">No cases available</option>`;
        return;
    }

    cases.forEach((item, index) => {
        const option = document.createElement("option");

        option.value = index;
        option.textContent = `${item.case} — ${item.station}`;
        option.dataset.case = item.case;
        option.dataset.station = item.station;

        caseSelect.appendChild(option);
    });

    updateSelectedStation();
}

function updateSelectedStation() {
    const selected = caseSelect.options[caseSelect.selectedIndex];

    localStation.innerHTML = "";

    if (selected && selected.dataset.station) {
        const option = document.createElement("option");

        option.value = selected.dataset.station;
        option.textContent = selected.dataset.station;

        localStation.appendChild(option);
    }
}

async function loadLocalExplanation() {
    const horizon = horizonSelect.value;
    const selected = caseSelect.options[caseSelect.selectedIndex];

    if (!selected || !selected.dataset.case) {
        showStatus("Please select a historical test case.", true);
        return;
    }

    try {
        showStatus("Loading local SHAP explanation...");

        const params = new URLSearchParams({
            case: selected.dataset.case,
            station: localStation.value
        });

        const data = await fetchAPI(
            `/explainability/local/${horizon}?${params.toString()}`
        );

        const features = data.features || [];

        if (!features.length) {
            throw new Error("No local explanation data available.");
        }

        const sorted = [...features].sort((a, b) =>
            Math.abs(Number(b.shap_value)) -
            Math.abs(Number(a.shap_value))
        );

        const labels = sorted.map(item => item.feature);
        const values = sorted.map(item => Number(item.shap_value));

        destroyChart(localChart);

        localChart = new Chart(
            document.getElementById("localShapChart"),
            {
                type: "bar",
                data: {
                    labels,
                    datasets: [{
                        label: "SHAP Contribution",
                        data: values
                    }]
                },
                options: {
                    indexAxis: "y",
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: { display: false }
                    },
                    scales: {
                        x: {
                            title: {
                                display: true,
                                text: "SHAP Value (positive raises prediction)"
                            }
                        }
                    }
                }
            }
        );

        document.getElementById("localDescription").textContent =
            `${data.description || "Local SHAP explanation"} | ` +
            `Station: ${data.station || localStation.value} | ` +
            `Target time: ${data.target_time || "--"}`;

        document.getElementById("localTableBody").innerHTML =
            sorted.map(item => `
                <tr>
                    <td>${item.feature}</td>
                    <td>${item.value ?? "--"}</td>
                    <td>${Number(item.shap_value).toFixed(4)}</td>
                </tr>
            `).join("");

        showStatus("Local explanation loaded successfully.");

    } catch (error) {
        console.error(error);
        showStatus(error.message, true);
    }
}

async function loadPage() {
    const horizon = horizonSelect.value;

    try {
        showStatus(`Loading ${horizon}-hour explainability data...`);

        await Promise.all([
            loadGlobalExplanation(horizon),
            loadFeatureImportance(horizon),
            loadCases(horizon)
        ]);

        showStatus(
            `${horizon}-hour explainability data loaded successfully.`
        );

    } catch (error) {
        console.error(error);
        showStatus(error.message, true);
    }
}
const refreshButton = document.getElementById("refreshButton");

horizonSelect.addEventListener("change", loadPage);
caseSelect.addEventListener("change", updateSelectedStation);
localButton.addEventListener("click", loadLocalExplanation);

if (refreshButton) {
    refreshButton.addEventListener("click", loadPage);
}

loadPage();
