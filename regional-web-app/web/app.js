import { resourceLink, setupGuide, title } from "./guide.js";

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
  "score-note", "condition-resource", "model-facts", "model-validation",
].map((id) => [id, document.getElementById(id)]));

let catalog = null;
let photo = null;
let previewURL = null;
let request = null;
let latestResult = null;
let cachedPrediction = null;
let modelLabels = new Set();
const guide = setupGuide((plant) => {
  ui.group.value = "";
  replaceOptions(ui.plant, "Automatic", availablePlants());
  ui.plant.value = plant;
  updateConditions();
  clearResults();
  ui.plant.focus();
});

function percent(score) {
  if (score > 0 && score < 0.0005) return "<0.05%";
  if (score > 0.9995 && score < 1) return ">99.95%";
  return `${(score * 100).toFixed(1)}%`;
}

function replaceOptions(select, defaultText, choices) {
  const previous = select.value;
  select.replaceChildren(new Option(defaultText, ""));
  for (const key of choices) select.add(new Option(title(key), key));
  if (choices.includes(previous)) select.value = previous;
}

function availablePlants() {
  return Object.keys(catalog).filter((plant) => !ui.group.value || groupPlants[ui.group.value].includes(plant));
}

function updateConditions() {
  const plants = ui.plant.value ? [ui.plant.value] : availablePlants();
  const choices = [...new Set(plants.flatMap((plant) => catalog[plant]))].sort();
  replaceOptions(ui.condition, "Unknown", choices);
}

function clearResults() {
  request?.abort();
  request = null;
  latestResult = null;
  ui.results.hidden = ui["run-error"].hidden = ui["view-results"].hidden = true;
  ui.empty.hidden = false;
  ui.empty.textContent = emptyText;
  ui["run-status"].textContent = "";
  ui.run.removeAttribute("aria-disabled");
  ui.run.textContent = "Check photo";
  ui.run.disabled = !catalog || !photo;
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
  ui.run.disabled = !catalog;
}

function showError(message) {
  ui["run-error"].textContent = message;
  ui["run-error"].hidden = false;
}

async function renderConditionResource(result) {
  ui["condition-resource"].hidden = true;
  const notes = await guide.loadReference();
  if (latestResult !== result) return;
  const resource = notes[result.ranking[0].label];
  ui["condition-resource"].replaceChildren();
  if (resource) {
    ui["condition-resource"].append(resourceLink(resource));
    ui["condition-resource"].hidden = false;
  }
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
  const reference = ui.condition.value;
  if (!latestResult || !reference) return;
  const { ranking } = latestResult;
  const index = ranking.findIndex(({ label }) => label.split("__")[1] === reference);
  if (index < 0) return;
  ui.reference.textContent = index === 0
    ? `The top match is your selected condition, ${title(reference)}.`
    : `${title(reference)} ranked ${index + 1} of ${ranking.length} (${percent(ranking[index].score)} model score).`;
  ui.reference.hidden = false;
}

function render(result) {
  const { ranking, crop, automatic_label: automatic } = result;
  ui.predictions.replaceChildren();
  for (const { label, score } of ranking.slice(0, 3)) {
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
    row.append(description, value);
    item.append(row);
    ui.predictions.append(item);
  }

  ui.scope.textContent = crop ? `${title(crop)} results` : "Automatic";
  ui["crop-note"].textContent = "In Automatic mode, the top match was for a different plant.";
  ui["crop-note"].hidden = !crop || automatic.startsWith(`${crop}__`);
  renderReference();
  ui.empty.hidden = true;
  ui.results.hidden = false;
  ui["view-results"].hidden = false;
  ui["score-note"].textContent =
    `Model scores rank ${modelLabels.size} learned labels. Unfamiliar photos can still receive a high score.`;
  renderConditionResource(result);
  ui["run-status"].textContent = "Photo checked. Results are ready.";
}

async function predict() {
  if (!catalog || !photo || request) return;
  clearResults();
  const crop = ui.plant.value || null;
  if (cachedPrediction && cachedPrediction.photo === photo) {
    try {
      const ranking = Object.entries(cachedPrediction.class_scores)
        .filter(([label]) => (crop ? label.startsWith(`${crop}__`) : true))
        .map(([label, score]) => ({ label, score }))
        .sort((a, b) => b.score - a.score);
      const result = {
        crop,
        automatic_label: cachedPrediction.automatic_label,
        ranking,
        class_scores: cachedPrediction.class_scores,
      };
      validateRanking(result, crop);
      latestResult = result;
      render(result);
    } catch (error) {
      ui.empty.textContent = "No result for this photo.";
      showError(error.message);
    }
    return;
  }
  const activePhoto = photo;
  const controller = new AbortController();
  request = controller;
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
    if (!response.ok) throw new Error(result?.error || "LeafCheck could not check this photo. Try again.");
    if (request !== controller) return;
    validateRanking(result, crop);
    if (result.class_scores && typeof result.class_scores === "object") {
      cachedPrediction = {
        photo: activePhoto,
        automatic_label: result.automatic_label,
        class_scores: result.class_scores,
      };
    }
    latestResult = result;
    render(result);
  } catch (error) {
    if (request !== controller) return;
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
  else renderReference();
});
ui.plant.addEventListener("change", () => {
  updateConditions();
  clearResults();
});
ui.condition.addEventListener("change", renderReference);
ui.run.addEventListener("click", predict);

function loadCatalog(status) {
  const catalog = Object.create(null);
  if (!status.ready || !Array.isArray(status.classes) || !status.classes.length ||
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

function displayModelDetails(model) {
  const identity = model?.recipe ? ` · ${model.recipe.replaceAll("_", " ")}` : "";
  ui["model-facts"].textContent = `${Object.keys(catalog).length} plants · ${modelLabels.size} crop–condition labels${identity}`;
  const validation = model?.validation;
  const validMetric = (value) => Number.isFinite(value) && value >= 0 && value <= 1;
  if (validation && validMetric(validation.accuracy) && validMetric(validation.macro_f1) &&
      Number.isInteger(validation.sample_count) && validation.sample_count > 0) {
    ui["model-validation"].textContent =
      `Saved clean validation · ${(validation.accuracy * 100).toFixed(2)}% accuracy · ${validation.macro_f1.toFixed(4)} macro F1 · ${validation.sample_count.toLocaleString()} photos`;
    ui["model-validation"].hidden = false;
  }
}

async function initialize() {
  ui["retry-status"].hidden = true;
  ui["model-status"].textContent = "Loading model…";
  try {
    const response = await fetch("/api/status", { signal: AbortSignal.timeout(requestTimeout) });
    if (!response.ok) throw new Error("Model server unavailable");
    const status = await response.json();
    catalog = loadCatalog(status);
    modelLabels = new Set(status.classes);
    guide.setCatalog(catalog);
    replaceOptions(ui.plant, "Automatic", availablePlants());
    updateConditions();
    ui.context.disabled = false;
    ui["model-status"].textContent = "Regional model ready";
    displayModelDetails(status.model);
    clearResults();
  } catch {
    catalog = null;
    ui.context.disabled = true;
    clearResults();
    ui["retry-status"].hidden = false;
    ui["model-status"].textContent = "Model unavailable";
    ui["model-facts"].textContent = "Model details will appear when the Regional model connects.";
    showError("Open the address printed by the LeafCheck launcher, then retry the connection.");
  }
}

ui["retry-status"].addEventListener("click", initialize);

initialize();
