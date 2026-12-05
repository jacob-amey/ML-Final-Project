import { guideLink, diagnosticLink, setupReference } from "./guide.js";
import { percent, title } from "./format.js";
import { setupNavigation } from "./navigation.js";
import { saveScan, setupHistory } from "./history.js";
import { showModelInfo } from "./info.js";

const groupPlants = {
  fruit: ["apple", "blueberry", "cherry", "grape", "peach", "strawberry"],
  vegetable: ["bell_pepper", "cabbage", "carrot", "cucumber", "onion", "pea", "potato", "pumpkin", "squash", "tomato", "zucchini"],
  field: ["bean", "corn", "rice", "rye", "sorghum", "soybean", "wheat"],
  tea: ["tea"],
};
const fileHint = "JPEG or PNG · up to 10 MB and 25 megapixels";
const emptyText = "Check a photo to see the top matches and their scores.";
const imageTypes = new Set(["image/jpeg", "image/jpg", "image/pjpeg", "image/png", "image/mpo", "image/x-mpo"]);
const requestTimeout = 20000;
const maxBytes = 10 * 1024 * 1024;
const ui = Object.fromEntries([
  "model-status", "context", "photo", "drop-zone", "preview", "file-info",
  "choose-photo", "drop-hint", "remove-photo", "plant", "group", "condition",
  "run", "run-error", "run-status", "results", "predictions", "reference",
  "crop-note", "scope", "empty", "view-results", "retry-status",
  "score-note", "top-score", "condition-resource", "model-facts", "model-download",
  "crop-disagreement", "use-automatic", "mode-note", "plant-note", "system-line", "status-detail",
  "history-notice",
].map((id) => [id, document.getElementById(id)]));

let catalog = null;
let photo = null;
let previewURL = null;
let request = null;
let latestResult = null;
let cachedPrediction = null;
let modelLabels = new Set();
let modelReady = false;
let modelVersion = null;
let checkpoint = null;
let knownCondition = "";
let activePage = "home";
let activeParams = new URLSearchParams();
let backendState = "initializing";
let lastStatusKey = "";
let statusRequest = null;
let statusTimer;

const renderHistory = setupHistory();
const reference = setupReference((plant) => {
  ui.group.value = "";
  replaceOptions(ui.plant, "Automatic", availablePlants());
  ui.plant.value = plant;
  updateConditions();
  clearResults();
  location.hash = "home";
});

setupNavigation((page, params) => {
  activePage = page;
  activeParams = params;
  if (page === "history") renderHistory();
  reference.show(page, params);
});

function replaceOptions(select, defaultText, choices) {
  const previous = select.value;
  select.replaceChildren(new Option(defaultText, ""));
  for (const key of choices) select.add(new Option(title(key), key));
  if (choices.includes(previous)) select.value = previous;
}

function availablePlants() {
  const group = groupPlants[ui.group.value];
  return Object.keys(catalog).sort().filter((plant) => !group || group.includes(plant) || plant === ui.plant.value);
}

function updateConditions() {
  const plant = ui.plant.value;
  const plants = plant ? [plant] : Object.keys(catalog);
  const choices = [...new Set(plants.flatMap((key) => catalog[key]))].sort();
  replaceOptions(ui.condition, "Unknown", choices);
  const conflict = Boolean(knownCondition && !choices.includes(knownCondition));
  if (conflict) ui.condition.add(new Option(`${title(knownCondition)} (outside this crop’s labels)`, knownCondition));
  ui.condition.value = knownCondition;

  const scope = plant
    ? `Crop-guided mode shows only ${title(plant)} conditions, using their original scores.`
    : `Automatic mode ranks all ${modelLabels.size} crop–condition labels.`;
  const comparison = conflict
    ? ` ${title(knownCondition)} is saved for this scan. Switch to Automatic to compare it with the full ranking.`
    : knownCondition ? ` ${title(knownCondition)} is for comparison only.` : "";
  ui["mode-note"].textContent = scope + comparison;
  ui["mode-note"].dataset.conflict = String(conflict);

  const outsideGroup = plant && ui.group.value && !groupPlants[ui.group.value].includes(plant);
  ui["plant-note"].textContent = outsideGroup
    ? "Your selected plant stays in the list when you change the crop group."
    : "Choose a plant to narrow the results.";
}

function clearResults() {
  request?.abort();
  request = null;
  latestResult = null;
  ui.results.hidden = ui["run-error"].hidden = ui["view-results"].hidden = ui["history-notice"].hidden = true;
  ui.empty.hidden = false;
  ui.empty.textContent = emptyText;
  ui["run-status"].textContent = "";
  ui.run.removeAttribute("aria-disabled");
  ui.run.textContent = "Check photo";
  ui.run.disabled = !modelReady || !photo;
  updateStatusDisplay();
}

function selectPhoto(file) {
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = null;
  photo = null;
  cachedPrediction = null;
  ui.preview.hidden = true;
  ui.preview.removeAttribute("src");
  ui["choose-photo"].textContent = "Choose photo";
  ui["drop-hint"].hidden = false;
  ui["remove-photo"].hidden = true;
  ui["file-info"].textContent = fileHint;
  clearResults();

  if (!file) return;
  if (!file.size || file.size > maxBytes) {
    showError(file.size ? "Choose a photo up to 10 MB." : "The selected file is empty.");
    return;
  }

  if (file.type && file.type !== "application/octet-stream" && !imageTypes.has(file.type)) {
    showError("Choose a JPEG or PNG photo. Export HEIC or other formats first.");
    return;
  }
  photo = file;
  previewURL = URL.createObjectURL(photo);
  ui.preview.src = previewURL;
  ui["choose-photo"].textContent = "Change photo";
  ui["drop-hint"].hidden = true;
  ui["remove-photo"].hidden = false;
  ui["file-info"].textContent = file.name;
  ui.run.disabled = !modelReady;
}

function showError(message) {
  ui["run-error"].textContent = message;
  ui["run-error"].hidden = false;
}

async function renderConditionResource(result) {
  const [crop, condition] = result.ranking[0].label.split("__");
  const panel = ui["condition-resource"];
  panel.replaceChildren(guideLink(crop), " · ", diagnosticLink(crop, condition));
  panel.hidden = false;
  const note = await reference.summary(crop, condition);
  if (latestResult === result && note?.signs) panel.prepend(note.signs, document.createElement("br"));
}

function validateRanking(payload, crop) {
  const ranking = payload?.ranking;
  const expectedCount = crop ? catalog[crop].length : modelLabels.size;
  if (payload?.crop !== crop || !Array.isArray(ranking) || ranking.length !== expectedCount ||
      new Set(ranking.map((entry) => entry?.label)).size !== expectedCount ||
      !modelLabels.has(payload.automatic_label) ||
      !ranking.every((entry, index) =>
        entry && modelLabels.has(entry.label) && (!crop || entry.label.startsWith(`${crop}__`)) &&
        Number.isFinite(entry.score) && entry.score >= 0 && entry.score <= 1 &&
        (index === 0 || entry.score <= ranking[index - 1].score))) {
    throw new Error("LeafCheck returned an unreadable result. Check the photo again.");
  }
}

function renderReference() {
  ui.reference.hidden = true;
  if (!latestResult || !knownCondition) return;
  const { ranking } = latestResult;
  const index = ranking.findIndex(({ label }) => label.split("__")[1] === knownCondition);
  if (index < 0) return;
  ui.reference.textContent = index === 0
    ? `The top match is your selected condition, ${title(knownCondition)}.`
    : `${title(knownCondition)} ranked ${index + 1} of ${ranking.length} (${percent(ranking[index].score)} model score).`;
  ui.reference.hidden = false;
}

function render(result) {
  const { ranking, crop, automatic_label: automatic } = result;
  ui.predictions.replaceChildren();
  for (const [index, { label, score }] of ranking.slice(0, 3).entries()) {
    const [plant, condition] = label.split("__");
    const item = document.createElement("li");
    item.className = "prediction";
    const row = document.createElement("div");
    row.className = "prediction-row";
    const description = document.createElement("div");
    description.className = "prediction-label";
    const name = document.createElement("strong");
    name.textContent = title(condition);
    description.append(name);
    if (condition !== "healthy") {
      const cropName = document.createElement("small");
      cropName.textContent = title(plant);
      description.append(cropName);
    }
    const value = document.createElement("span");
    value.className = "score";
    value.textContent = percent(score);
    row.append(description);
    if (index > 0) row.append(value);
    item.append(row);
    ui.predictions.append(item);
  }

  ui.scope.textContent = crop ? `Crop-guided · ${title(crop)}` : "Automatic";
  const automaticCrop = automatic.split("__")[0];
  ui["crop-note"].textContent = `Automatic mode ranked ${title(automaticCrop)} first. Check the plant selection if you expected a different crop.`;
  ui["crop-disagreement"].hidden = !crop || crop === automaticCrop;
  renderReference();
  ui.empty.hidden = true;
  ui.results.hidden = false;
  ui["view-results"].hidden = false;
  ui["top-score"].textContent = percent(ranking[0].score);
  ui["score-note"].textContent = "Confidence is the model’s score for its first match. Unfamiliar photos can still score highly.";
  renderConditionResource(result);
  ui["run-status"].textContent = "Photo checked. Results are ready.";
}

function completeScan(result, scan) {
  latestResult = result;
  render(result);
  saveScan({ ...scan, result }).then(() => {
    if (activePage === "history") renderHistory();
  }).catch(() => {
    if (latestResult !== result) return;
    ui["history-notice"].textContent = "This scan could not be saved in this browser.";
    ui["history-notice"].hidden = false;
  });
}

async function predict(event) {
  if (!modelReady || !photo || request || event.detail > 1) return;
  clearResults();
  const crop = ui.plant.value || null;
  const activePhoto = photo;
  const scan = { filename: activePhoto.name, crop, condition: knownCondition || null, modelVersion };
  if (cachedPrediction && cachedPrediction.photo === activePhoto && backendState === "ready") {
    try {
      const ranking = Object.entries(cachedPrediction.class_scores)
        .filter(([label]) => !crop || label.startsWith(`${crop}__`))
        .map(([label, score]) => ({ label, score }))
        .sort((a, b) => b.score - a.score);
      const result = { crop, automatic_label: cachedPrediction.automatic_label, ranking };
      validateRanking(result, crop);
      completeScan(result, scan);
    } catch (error) {
      ui.empty.textContent = "No result for this photo.";
      showError(error.message);
    }
    return;
  }
  const controller = new AbortController();
  request = controller;
  updateStatusDisplay();
  ui.run.setAttribute("aria-disabled", "true");
  ui.run.textContent = "Checking…";
  ui.empty.textContent = "Checking photo…";
  const query = new URLSearchParams();
  if (crop) query.set("crop", crop);
  const timeout = setTimeout(() => controller.abort("timeout"), requestTimeout);
  try {
    const url = query.size ? `/api/predict/regional?${query}` : "/api/predict/regional";
    const response = await fetch(url, {
      method: "POST", body: activePhoto, signal: controller.signal,
      headers: { "Content-Type": "application/octet-stream" },
    });
    const result = await response.json().catch(() => null);
    if (!response.ok) {
      if (response.status >= 500) refreshStatus();
      throw new Error(result?.error || "LeafCheck could not check this photo. Try again.");
    }
    if (request !== controller) return;
    validateRanking(result, crop);
    if (result.class_scores && typeof result.class_scores === "object") {
      cachedPrediction = {
        photo: activePhoto,
        automatic_label: result.automatic_label,
        class_scores: result.class_scores,
      };
    }
    completeScan(result, scan);
  } catch (error) {
    if (request !== controller) return;
    if (error instanceof TypeError || controller.signal.reason === "timeout") refreshStatus();
    ui.empty.textContent = "No result for this photo.";
    const message = controller.signal.reason === "timeout"
      ? "LeafCheck took too long. Check that the launcher is running and try again."
      : error instanceof TypeError ? "Check that the launcher is still running, then try again." : error.message;
    showError(message);
  } finally {
    clearTimeout(timeout);
    if (request === controller) {
      request = null;
      ui.run.removeAttribute("aria-disabled");
      ui.run.textContent = "Check photo";
      updateStatusDisplay();
    }
  }
}

ui.preview.addEventListener("load", () => { ui.preview.hidden = false; });
ui.preview.addEventListener("error", () => { ui.preview.hidden = true; });
ui.photo.addEventListener("change", () => {
  if (ui.photo.files.length) selectPhoto(ui.photo.files[0]);
  ui.photo.value = "";
});
ui["remove-photo"].addEventListener("click", () => {
  selectPhoto(null);
  ui.photo.focus();
});
ui["drop-zone"].addEventListener("dragover", (event) => {
  event.preventDefault();
  ui["drop-zone"].classList.add("is-dragging");
});
ui["drop-zone"].addEventListener("dragleave", () => ui["drop-zone"].classList.remove("is-dragging"));
ui["drop-zone"].addEventListener("drop", (event) => {
  event.preventDefault();
  ui["drop-zone"].classList.remove("is-dragging");
  if (event.dataTransfer.files.length > 1) showError("Drop one leaf photo at a time.");
  else if (event.dataTransfer.files.length === 1) selectPhoto(event.dataTransfer.files[0]);
});
window.addEventListener("dragover", (event) => {
  if (event.dataTransfer.types.includes("Files")) event.preventDefault();
});
window.addEventListener("drop", (event) => {
  if (event.dataTransfer.types.includes("Files")) event.preventDefault();
});
ui.group.addEventListener("change", () => {
  const previousPlant = ui.plant.value;
  replaceOptions(ui.plant, "Automatic", availablePlants());
  updateConditions();
  if (ui.plant.value !== previousPlant) clearResults();
});
ui.plant.addEventListener("change", () => {
  updateConditions();
  clearResults();
});
ui.condition.addEventListener("change", () => {
  knownCondition = ui.condition.value;
  updateConditions();
  renderReference();
});
ui["use-automatic"].addEventListener("click", () => {
  ui.plant.value = "";
  updateConditions();
  clearResults();
  ui.run.focus();
});
ui.run.addEventListener("click", predict);

function loadCatalog(status) {
  const catalog = Object.create(null);
  if (!Array.isArray(status.classes) || !status.classes.length ||
      new Set(status.classes).size !== status.classes.length) throw new Error("Model catalog unavailable");
  for (const label of status.classes) {
    const parts = typeof label === "string" ? label.split("__") : [];
    if (parts.length !== 2 || !parts.every((part) => /^[a-z0-9]+(?:_[a-z0-9]+)*$/.test(part))) {
      throw new Error("Invalid model label");
    }
    const [plant, condition] = parts;
    (catalog[plant] ??= []).push(condition);
  }
  return catalog;
}

const statuses = {
  initializing: ["Initializing", "The local backend is loading the regional model."],
  ready: ["System operational", "The local backend and regional model are available."],
  processing: ["Processing", "The regional model is checking your photo."],
  limited: ["Limited functionality", "The local backend responded. The model needs attention. Retry the scan or check the launcher’s terminal."],
  unavailable: ["System unavailable", "LeafCheck could not reach its local backend. Start the launcher and retry."],
};

function updateStatusDisplay() {
  const state = request ? "processing" : backendState;
  const [label, detail] = statuses[state];
  ui["system-line"].dataset.state = state;
  if (ui["model-status"].textContent !== label) ui["model-status"].textContent = label;
  if (ui["status-detail"].textContent !== detail) ui["status-detail"].textContent = detail;
  ui["retry-status"].hidden = state !== "limited" && state !== "unavailable";
}

async function readStatus() {
  try {
    const response = await fetch("/api/status", { signal: AbortSignal.timeout(2500), cache: "no-store" });
    if (!response.ok) throw new Error("Local backend unavailable");
    const status = await response.json();
    if (!Object.hasOwn(statuses, status.state) || typeof status.ready !== "boolean") {
      throw new Error("Unreadable system state");
    }
    backendState = status.state;
    modelReady = status.ready;
    if (status.classes?.length) {
      const statusKey = `${status.checkpoint_sha256}:${modelReady}`;
      if (lastStatusKey !== statusKey) {
        const nextCatalog = loadCatalog(status);
        if (checkpoint !== status.checkpoint_sha256) cachedPrediction = null;
        checkpoint = status.checkpoint_sha256;
        catalog = nextCatalog;
        modelLabels = new Set(status.classes);
        modelVersion = status.model?.version ?? modelVersion;
        reference.setCatalog(catalog);
        reference.show(activePage, activeParams);
        replaceOptions(ui.plant, "Automatic", availablePlants());
        updateConditions();
        showModelInfo(catalog, status.model, modelReady);
        lastStatusKey = statusKey;
      }
    } else if (!catalog) {
      ui["model-facts"].textContent = statuses[backendState][1];
    }
  } catch {
    modelReady = false;
    backendState = "unavailable";
    if (!catalog) ui["model-facts"].textContent = statuses.unavailable[1];
  }
  ui.context.disabled = !modelReady;
  ui.run.disabled = !modelReady || !photo;
  ui["model-download"].hidden = !modelReady;
  updateStatusDisplay();
}

function refreshStatus() {
  if (statusRequest) return statusRequest;
  clearTimeout(statusTimer);
  statusRequest = readStatus().finally(() => {
    statusRequest = null;
    statusTimer = setTimeout(refreshStatus, backendState === "ready" ? 12000 : 2000);
  });
  return statusRequest;
}

ui["retry-status"].addEventListener("click", refreshStatus);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) refreshStatus();
});
refreshStatus();
