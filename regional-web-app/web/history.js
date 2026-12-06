import { element, link, matchesSearch, percent, title } from "./format.js";
import { pageLink } from "./navigation.js";

export const historyKey = "leafcheck.scan-history.v1";
const dateFormat = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });
const describeMode = (mode) => mode === "guided" ? "Filtered" : "Automatic";
const describeMatch = (label) => {
  const [crop, condition] = label.split("__");
  return `${title(condition)} · ${title(crop)}`;
};

function readScans() {
  const records = JSON.parse(localStorage.getItem(historyKey) ?? "[]");
  if (!Array.isArray(records)) throw new Error("Unexpected history format");
  return records.filter((scan) => scan && typeof scan.id === "string" &&
    typeof scan.filename === "string" && Number.isFinite(Date.parse(scan.time)) &&
    Array.isArray(scan.matches) && scan.matches.length > 0 &&
    scan.matches.every((match) => match && typeof match.label === "string" && match.label.includes("__") &&
      Number.isFinite(match.score) && match.score >= 0 && match.score <= 1));
}

function updateScans(action) {
  // Serialize changes across open tabs when the browser supports Web Locks.
  const locks = navigator.locks;
  return locks ? locks.request(historyKey, action) : Promise.resolve().then(action);
}

export async function saveScan({ filename, group, crop, condition, modelVersion, result }) {
  const scan = {
    id: crypto.randomUUID(),
    time: new Date().toISOString(),
    filename,
    mode: group || crop || condition ? "guided" : "automatic",
    ...(group ? { knownGroup: group } : {}),
    knownCrop: crop,
    knownCondition: condition,
    modelVersion,
    matches: result.ranking.slice(0, 3),
    automaticMatch: result.automatic_label,
  };
  return updateScans(() => {
    localStorage.setItem(historyKey, JSON.stringify([...readScans(), scan]));
    return scan;
  });
}

export function deleteScan(scanId) {
  return updateScans(() => {
    localStorage.setItem(historyKey, JSON.stringify(readScans().filter(({ id }) => id !== scanId)));
  });
}

export function clearScans() {
  return updateScans(() => localStorage.removeItem(historyKey));
}

export function setupHistory() {
  const get = (name) => document.getElementById(`history-${name}`);
  const search = get("search");
  const crop = get("crop");
  const condition = get("condition");
  const mode = get("mode");
  const sort = get("sort");
  const filters = get("filters");
  const actions = get("actions");
  const message = get("message");
  const list = get("list");
  const dialog = document.getElementById("clear-dialog");

  function options(select, label, items) {
    const active = select.value;
    const unique = [...new Set(items.filter(Boolean))].sort();
    select.replaceChildren(new Option(label, ""), ...unique.map((value) => new Option(title(value), value)));
    if (unique.includes(active)) select.value = active;
  }

  function renderRecord(scan) {
    const [predictedCrop, predictedCondition] = scan.matches[0].label.split("__");
    const item = element("li");
    const details = element("details");
    const summary = element("summary");
    summary.append(element("strong", scan.filename), element("span", describeMatch(scan.matches[0].label)),
      element("span", `${percent(scan.matches[0].score)} confidence`));
    const time = element("time", dateFormat.format(new Date(scan.time)));
    time.dateTime = scan.time;
    const meta = element("p");
    meta.append(time, ` · ${describeMode(scan.mode)}`);
    const filters = [scan.knownGroup, scan.knownCrop && title(scan.knownCrop),
      scan.knownCondition && title(scan.knownCondition)].filter(Boolean);
    const selections = element("p", filters.length ? `Your selections · ${filters.join(" · ")}` : "All supported labels");
    const scores = element("ol");
    for (const match of scan.matches) {
      scores.append(element("li", `${describeMatch(match.label)} (${percent(match.score)} model confidence)`));
    }
    const references = element("p");
    references.append(
      link("Read about this match in the guide", pageLink("crop-guide", { crop: predictedCrop, condition: predictedCondition })),
    );
    const remove = element("button", "Delete scan");
    remove.className = "text-button danger";
    remove.type = "button";
    remove.setAttribute("aria-label", `Delete scan of ${scan.filename}`);
    remove.addEventListener("click", async () => {
      try {
        await deleteScan(scan.id);
        render();
        (list.querySelector("summary") ?? document.getElementById("history-title")).focus();
      } catch {
        message.textContent = "This browser could not delete the scan.";
      }
    });
    details.append(summary, meta, selections, scores);
    if (scan.automaticMatch && scan.automaticMatch !== scan.matches[0].label) {
      details.append(element("p", `Automatic first match: ${describeMatch(scan.automaticMatch)}`));
    }
    if (scan.modelVersion) details.append(element("p", `Model: ${scan.modelVersion}`));
    details.append(references, remove);
    item.append(details);
    return item;
  }

  function render() {
    list.replaceChildren();
    actions.hidden = filters.hidden = true;
    let records;
    try {
      records = readScans();
    } catch {
      message.textContent = "Scan history is unavailable in this browser.";
      return;
    }
    if (!records.length) {
      search.value = crop.value = condition.value = mode.value = "";
      sort.value = "newest";
      message.replaceChildren("No saved scans yet. ", link("Check a leaf", "#home"), " to add your first result.");
      return;
    }
    actions.hidden = filters.hidden = false;
    const rows = records.map((scan) => {
      const [predictedCrop, predictedCondition] = scan.matches[0].label.split("__");
      return { scan, crops: [predictedCrop, scan.knownCrop], conditions: [predictedCondition, scan.knownCondition] };
    });
    options(crop, "All crops", rows.flatMap((row) => row.crops));
    options(condition, "All conditions", rows.flatMap((row) => row.conditions));
    const selected = rows.filter(({ scan, crops, conditions }) =>
      (!crop.value || crops.includes(crop.value)) &&
      (!condition.value || conditions.includes(condition.value)) &&
      (!mode.value || scan.mode === mode.value) &&
      matchesSearch(search.value, [scan.filename, scan.knownGroup, ...crops, ...conditions])
    );
    selected.sort((a, b) => sort.value === "oldest"
      ? a.scan.time.localeCompare(b.scan.time)
      : b.scan.time.localeCompare(a.scan.time));
    message.textContent = selected.length
      ? `${selected.length} of ${records.length} saved ${records.length === 1 ? "scan" : "scans"}`
      : "No scans match these filters.";
    for (const { scan } of selected) list.append(renderRecord(scan));
  }

  search.addEventListener("input", render);
  for (const select of [crop, condition, mode, sort]) select.addEventListener("change", render);
  window.addEventListener("storage", (event) => {
    if (event.key === historyKey || event.key === null) render();
  });
  get("clear").addEventListener("click", () => {
    dialog.returnValue = "cancel";
    dialog.showModal();
  });
  dialog.addEventListener("close", async () => {
    if (dialog.returnValue !== "clear") return;
    try {
      await clearScans();
      render();
      document.getElementById("history-title").focus();
    } catch {
      message.textContent = "This browser could not clear scan history.";
    }
  });
  get("export").addEventListener("click", () => {
    try {
      const url = URL.createObjectURL(new Blob([JSON.stringify(readScans(), null, 2)], { type: "application/json" }));
      const download = link("", url);
      download.download = "leafcheck-history.json";
      document.body.append(download);
      download.click();
      download.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch {
      message.textContent = "This browser could not export the scan history.";
    }
  });
  return render;
}
