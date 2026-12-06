import { element, link, matchesSearch, title } from "./format.js";
import { pageLink } from "./navigation.js";

export function guideLink(crop, condition) {
  return link(condition ? "Read about this match in the guide" : "Open the Crop & Disease Guide",
    pageLink("crop-guide", condition ? { crop, condition } : { crop }));
}

async function readLocal(file) {
  try {
    const response = await fetch(file);
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}

export function setupReference(onPlantSelected) {
  const get = (id) => document.getElementById(id);
  const mode = get("guide-mode");
  const plant = get("guide-plant");
  const condition = get("guide-condition");
  const search = get("guide-search");
  const cropPanel = get("guide-crop");
  const diseasePanel = get("guide-disease");
  const browse = get("guide-browse");
  const list = get("guide-list");
  const count = get("guide-count");
  let catalog = {};
  let health;
  let agriculture;
  let healthRequest;
  let agricultureRequest;

  function addSource(parent, data, key) {
    const source = data?.sources[key];
    if (source) {
      const paragraph = element("p");
      paragraph.append(link(source.name, source.url));
      parent.append(paragraph);
    }
  }

  function updateConditions() {
    const choices = [...(catalog[plant.value] ?? [])].sort();
    const selected = condition.value;
    condition.replaceChildren(new Option(choices.length ? "Choose a condition" : "Choose a plant first", ""),
      ...choices.map((key) => new Option(title(key), key)));
    if (choices.includes(selected)) condition.value = selected;
    condition.disabled = !choices.length;
  }

  function scanButton(label, crop, selectedCondition = "") {
    const button = element("button", label);
    button.type = "button";
    button.className = "text-button";
    button.addEventListener("click", () => onPlantSelected(crop, selectedCondition));
    return button;
  }

  function renderDisease() {
    diseasePanel.replaceChildren();
    if (!plant.value) {
      diseasePanel.append(element("p", "Choose a plant in the Crop Guide to see its conditions."));
      return;
    }
    if (!condition.value) {
      diseasePanel.append(element("p", "Choose a condition to compare its symptoms."));
      return;
    }

    const crop = plant.value;
    const selected = condition.value;
    diseasePanel.append(element("h3", title(selected)));
    if (!health) {
      diseasePanel.append(element("p", health === null ? "Condition notes are unavailable." : "Loading condition notes…"));
      return;
    }

    const content = health.conditions[`${crop}__${selected}`] ?? (selected === "healthy" ? health.healthy : null);
    if (content) {
      const details = element("dl");
      details.className = "disease-facts";
      for (const [key, heading] of [
        ["what", "About this condition"], ["signs", "What to look for"], ["context", "Disease context"],
        ["respond", "Next steps"], ["prevent", "Prevention"],
      ]) {
        if (content[key]) details.append(element("dt", heading), element("dd", content[key]));
      }
      diseasePanel.append(details);
      addSource(diseasePanel, health, content.source);
    } else {
      diseasePanel.append(element("p", "See the crop resource for symptom and diagnosis guidance."));
      addSource(diseasePanel, health, health.crops[crop]?.diagnosticSource);
    }
    diseasePanel.append(scanButton("Use this condition in a scan", crop, selected));
  }

  function renderPlant() {
    const key = plant.value;
    cropPanel.hidden = !key;
    count.textContent = plant.disabled ? "The plant list appears when LeafCheck connects." : "";
    cropPanel.replaceChildren();
    if (key) {
      const facts = health?.crops[key];
      cropPanel.append(element("h3", title(key)));
      if (facts) {
        if (facts.scientific) cropPanel.append(element("i", facts.scientific));
        cropPanel.append(element("p", facts.description), element("p", facts.regional));
        addSource(cropPanel, health, facts.regionalSource);
        if (facts.care) cropPanel.append(element("p", facts.care));
        if (facts.careSource !== facts.regionalSource) addSource(cropPanel, health, facts.careSource);
      } else {
        cropPanel.append(element("p", health === undefined ? "Loading growing notes…" : "Growing notes are unavailable."));
      }
      cropPanel.append(scanButton(`Use ${title(key)} for a scan`, key));
    }
    renderDisease();
  }

  function renderRegional() {
    const regional = mode.value === "regional";
    const method = get("guide-method");
    const regionalCount = get("guide-regional-count");
    const sources = get("guide-sources");
    method.textContent = regional
      ? "2022 USDA acreage for 14 Western New York and Finger Lakes counties. County values withheld by USDA are excluded."
      : "Examples from Cornell growing guides and New York crop records.";
    sources.replaceChildren();
    list.replaceChildren();
    const rows = regional ? agriculture?.crops : agriculture?.garden;
    if (!rows) {
      regionalCount.textContent = agriculture === null ? "Regional crop records are unavailable." : "Loading regional crop records…";
      return;
    }
    const source = agriculture.sources[regional ? "field" : "vegetable"];
    sources.append(link(source.name, source.url));
    let matches = 0;
    const entries = document.createDocumentFragment();
    for (const row of rows) {
      const supported = row.plants.filter((key) => Object.hasOwn(catalog, key));
      const traits = supported.flatMap((key) => [
        health?.crops[key]?.scientific,
        ...catalog[key].flatMap((label) => [title(label), health?.conditions[`${key}__${label}`]?.signs]),
      ]);
      if (!matchesSearch(search.value, [row.name, row.note, ...traits])) continue;
      matches++;
      const item = element("li");
      const header = element("div");
      header.className = "guide-row";
      const coverage = plant.disabled ? "Model list unavailable" : supported.length ? "Model coverage" : "Outside model coverage";
      header.append(element("strong", row.name), element("span", coverage));
      item.append(header);
      if (regional) {
        const withheld = row.withheld ? ` · ${row.withheld} ${row.withheld === 1 ? "county" : "counties"} withheld` : "";
        item.append(element("p", `${row.acres.toLocaleString()} reported acres${withheld}`));
      }
      if (row.note) item.append(element("p", row.note));
      addSource(item, agriculture, row.source);
      for (const key of supported) {
        const paragraph = element("p");
        paragraph.append(link(`View ${title(key)}`, pageLink("crop-guide", { crop: key })));
        item.append(paragraph);
      }
      entries.append(item);
    }
    list.append(entries);
    regionalCount.textContent = matches ? `${matches} of ${rows.length} crop entries` : "No crops match that search.";
  }

  function isVisible() {
    return !get("crop-guide").hidden;
  }

  function showRegional() {
    if (!browse.open || !isVisible()) return;
    if (!agricultureRequest) {
      agricultureRequest = readLocal("crop-guide.json").then((guide) => {
        agriculture = guide;
        if (browse.open && isVisible()) renderRegional();
      });
    }
    renderRegional();
  }

  function render() {
    if (!healthRequest) {
      healthRequest = readLocal("field-notes.json").then((notes) => {
        health = notes;
        if (!isVisible()) return;
        renderPlant();
        if (browse.open) renderRegional();
      });
    }
    renderPlant();
    showRegional();
  }

  browse.addEventListener("toggle", showRegional);
  mode.addEventListener("change", showRegional);
  search.addEventListener("input", renderRegional);
  plant.addEventListener("change", () => {
    condition.value = "";
    updateConditions();
    renderPlant();
  });
  condition.addEventListener("change", renderDisease);

  return {
    show(page, params) {
      if (page !== "crop-guide") return;
      const requested = params.get("crop");
      if (requested && Object.hasOwn(catalog, requested)) {
        browse.open = false;
        plant.value = requested;
        updateConditions();
        condition.value = catalog[requested].includes(params.get("condition")) ? params.get("condition") : "";
      }
      render();
    },
    setCatalog(value) {
      catalog = value;
      const selected = plant.value;
      const plants = Object.keys(catalog).sort();
      plant.replaceChildren(new Option("Choose a plant", ""), ...plants.map((key) => new Option(title(key), key)));
      plant.disabled = !plants.length;
      if (plants.includes(selected)) plant.value = selected;
      updateConditions();
    },
  };
}
