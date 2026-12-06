import { guideLink, setupReference } from "./guide.js";
import { percent, title } from "./format.js";
import { setupNavigation } from "./navigation.js";
import { saveScan, setupHistory } from "./history.js";
import { showModelInfo } from "./info.js";

const fileHint = "JPEG or PNG · up to 10 MB and 25 megapixels";
const emptyText = "Check a photo to see the top matches and their scores.";
const imageTypes = new Set(["image/jpeg", "image/jpg", "image/pjpeg", "image/png", "image/mpo", "image/x-mpo"]);
const requestTimeout = 20000;
const maxBytes = 10 * 1024 * 1024;
const ui = Object.fromEntries([
  "model-status", "context", "photo", "drop-zone", "preview", "file-info",
  "choose-photo", "drop-hint", "remove-photo", "plant", "group", "condition",
  "run", "run-error", "run-status", "results", "predictions",
  "automatic-note", "scope", "empty", "view-results", "retry-status",
  "top-score", "condition-resource", "model-facts", "model-download",
  "scope-disagreement", "use-automatic", "mode-note",
  "history-notice",
].map((id) => [id, document.getElementById(id)]));

let catalog = {};
let groups = {};
let photo = null;
let previewURL = null;
let request = null;
let latestResult = null;
let cachedPrediction = null;
let modelLabels = new Set();
let modelReady = false;
let modelVersion = null;
let checkpoint = null;
let activePage = "home";
let activeParams = new URLSearchParams();
let backendState = "initializing";
let lastStatusKey = "";
let statusRequest = null;
let statusTimer;

const renderHistory = setupHistory();
const reference = setupReference((plant, condition) => {
  ui.group.value = "";
  updateFilters();
  ui.plant.value = plant;
  updateFilters();
  ui.condition.value = condition;
  if (condition) document.getElementById("photo-options").open = true;
  updateFilters();
  clearResults();
  location.hash = "home";
});

setupNavigation((page, params) => {
  activePage = page;
  activeParams = params;
  if (page === "history") renderHistory();
  reference.show(page, params);
});

function replaceOptions(select, defaultText, choices, describe = title) {
  const previous = select.value;
  select.replaceChildren(new Option(defaultText, ""), ...choices.map((key) => new Option(describe(key), key)));
  if (choices.includes(previous)) select.value = previous;
}

function selectedScope() {
  return { group: ui.group.value || null, crop: ui.plant.value || null, condition: ui.condition.value || null };
}

function eligibleLabels({ group, crop, condition }) {
  const plants = crop ? [crop] : group ? groups[group].plants : Object.keys(catalog);
  return new Set(plants.flatMap((plant) => catalog[plant]
    .filter((key) => !condition || key === condition).map((key) => `${plant}__${key}`)));
}

function describeScope({ group, crop, condition }) {
  return [group && groups[group]?.name, crop && title(crop), condition && title(condition)].filter(Boolean);
}

function updateFilters() {
  const previous = selectedScope();
  const plants = (groups[previous.group]?.plants ?? Object.keys(catalog)).slice().sort();
  replaceOptions(ui.plant, "Any plant", plants);
  const available = ui.plant.value ? [ui.plant.value] : plants;
  const conditions = [...new Set(available.flatMap((plant) => catalog[plant]))].sort();
  replaceOptions(ui.condition, "Any condition", conditions);
  const scope = selectedScope();
  const active = describeScope(scope);
  const cleared = (previous.crop && !scope.crop) || (previous.condition && !scope.condition);
  const context = active.length ? `Showing ${eligibleLabels(scope).size} matching labels when you scan.` :
    "Automatic uses every supported crop and condition.";
  ui["mode-note"].textContent = cleared ? `Incompatible filters were cleared. ${context}` : context;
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

function validateRanking(payload, scope, eligible) {
  const ranking = payload?.ranking;
  if (!payload || Object.keys(scope).some((key) => payload[key] !== scope[key]) ||
      !Array.isArray(ranking) || ranking.length !== eligible.size ||
      new Set(ranking.map((entry) => entry?.label)).size !== eligible.size ||
      !modelLabels.has(payload.automatic_label) ||
      !ranking.every((entry, index) => entry && eligible.has(entry.label) &&
        Number.isFinite(entry.score) && entry.score >= 0 && entry.score <= 1 &&
        (index === 0 || entry.score <= ranking[index - 1].score))) {
    throw new Error("LeafCheck returned an unreadable result. Check the photo again.");
  }
}

function render(result) {
  const { ranking, automatic_label: automatic } = result;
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
    const cropName = document.createElement("small");
    cropName.textContent = title(plant);
    description.append(cropName);
    const value = document.createElement("span");
    value.className = "score";
    value.textContent = percent(score);
    row.append(description);
    if (index > 0) row.append(value);
    item.append(row);
    ui.predictions.append(item);
  }

  const active = describeScope(result);
  ui.scope.textContent = active.length ? `Filtered · ${active.join(" · ")}` : "Automatic";
  const [automaticCrop, automaticCondition] = automatic.split("__");
  ui["automatic-note"].textContent = `Without filters, LeafCheck ranked ${title(automaticCondition)} on ${title(automaticCrop)} first.`;
  ui["scope-disagreement"].hidden = !active.length || ranking[0].label === automatic;
  ui.empty.hidden = true;
  ui.results.hidden = false;
  ui["view-results"].hidden = false;
  ui["top-score"].textContent = percent(ranking[0].score);
  const [crop, condition] = ranking[0].label.split("__");
  ui["condition-resource"].replaceChildren(guideLink(crop, condition));
  ui["condition-resource"].hidden = false;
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
  if (!modelReady || !photo || request || event?.detail > 1) return;
  clearResults();
  const scope = selectedScope();
  const eligible = eligibleLabels(scope);
  const activePhoto = photo;
  const scan = { filename: activePhoto.name, ...scope, group: groups[scope.group]?.name, modelVersion };
  if (cachedPrediction && cachedPrediction.photo === activePhoto && backendState === "ready") {
    try {
      const ranking = Object.entries(cachedPrediction.class_scores)
        .filter(([label]) => eligible.has(label))
        .map(([label, score]) => ({ label, score }))
        .sort((a, b) => b.score - a.score);
      const result = { ...scope, automatic_label: cachedPrediction.automatic_label, ranking };
      validateRanking(result, scope, eligible);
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
  for (const [key, value] of Object.entries(scope)) {
    if (value) query.set(key, value);
  }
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
    validateRanking(result, scope, eligible);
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
for (const select of [ui.group, ui.plant, ui.condition]) {
  select.addEventListener("change", () => {
    updateFilters();
    clearResults();
  });
}
ui["use-automatic"].addEventListener("click", () => {
  ui.group.value = ui.plant.value = ui.condition.value = "";
  updateFilters();
  clearResults();
  ui.run.focus();
  predict();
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
  const [label] = statuses[state];
  if (ui["model-status"].textContent !== label) ui["model-status"].textContent = label;
  ui["retry-status"].hidden = state !== "limited" && state !== "unavailable";
}

async function getStatus(brief = false) {
  const path = brief ? "/api/status?brief=1" : "/api/status";
  const response = await fetch(path, { signal: AbortSignal.timeout(2500), cache: "no-store" });
  if (!response.ok) throw new Error("Local backend unavailable");
  const status = await response.json();
  if (!Object.hasOwn(statuses, status.state) || typeof status.ready !== "boolean") {
    throw new Error("Unreadable system state");
  }
  return status;
}

async function readStatus() {
  try {
    let status = await getStatus(Boolean(lastStatusKey));
    const statusKey = (value) => `${value.checkpoint_sha256}:${value.ready}`;
    if (lastStatusKey && status.checkpoint_sha256 && lastStatusKey !== statusKey(status)) {
      status = await getStatus();
    }
    backendState = status.state;
    modelReady = status.ready;
    if (status.classes?.length && lastStatusKey !== statusKey(status)) {
      const nextCatalog = loadCatalog(status);
      if (checkpoint !== status.checkpoint_sha256) cachedPrediction = null;
      checkpoint = status.checkpoint_sha256;
      catalog = nextCatalog;
      groups = status.groups ?? {};
      modelLabels = new Set(status.classes);
      modelVersion = status.model?.version ?? modelVersion;
      reference.setCatalog(catalog);
      reference.show(activePage, activeParams);
      replaceOptions(ui.group, "All crop groups", Object.keys(groups), (key) => groups[key].name);
      updateFilters();
      showModelInfo(catalog, status.model, modelReady);
      lastStatusKey = statusKey(status);
    } else if (!lastStatusKey) {
      ui["model-facts"].textContent = statuses[backendState][1];
    }
  } catch {
    modelReady = false;
    backendState = "unavailable";
    if (!lastStatusKey) ui["model-facts"].textContent = statuses.unavailable[1];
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
    if (!document.hidden) statusTimer = setTimeout(refreshStatus, backendState === "ready" ? 15000 : 2000);
  });
  return statusRequest;
}

ui["retry-status"].addEventListener("click", refreshStatus);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) clearTimeout(statusTimer);
  else refreshStatus();
});
refreshStatus();
