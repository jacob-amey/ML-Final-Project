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
  const reference = get("guide-reference");
  const cropPanel = get("guide-crop");
  const diseasePanel = get("guide-disease");
  const records = get("guide-regional");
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

  function renderDisease() {
    diseasePanel.replaceChildren(element("h2", condition.value ? title(condition.value) : "Compare leaf symptoms"));
    if (!condition.value) {
      diseasePanel.append(element("p", "Choose a disease or condition to read its signs, context, and next steps."));
      return;
    }

    const facts = health?.crops[plant.value];
    const content = health?.conditions[`${plant.value}__${condition.value}`] ??
      (condition.value === "healthy" ? health?.healthy : null);
    if (!content) {
      diseasePanel.append(element("p", "The model covers this condition. Use the crop resource below for symptom and diagnosis guidance."));
      addSource(diseasePanel, health, facts?.diagnosticSource);
      return;
    }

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
  }

  function renderPlant() {
    const key = plant.value;
    reference.hidden = !key;
    count.textContent = key ? "" : plant.disabled
      ? "The supported plant list appears when LeafCheck connects."
      : "Choose a plant to get started.";
    cropPanel.replaceChildren();
    if (!key) return;
    const facts = health?.crops[key];
    cropPanel.append(element("h2", title(key)));
    if (facts) {
      if (facts.scientific) cropPanel.append(element("i", facts.scientific));
      cropPanel.append(element("p", facts.description), element("p", facts.regional));
      addSource(cropPanel, health, facts.regionalSource);
      if (facts.care) cropPanel.append(element("p", facts.care));
      if (facts.careSource !== facts.regionalSource) addSource(cropPanel, health, facts.careSource);
    } else {
      cropPanel.append(element("p", health ? "This plant is supported by the model." : "Loading the plant reference…"));
    }
    const use = element("button", `Use ${title(key)} for a scan`);
    use.type = "button";
    use.className = "text-button";
    use.addEventListener("click", () => onPlantSelected(key, condition.value));
    cropPanel.append(use);
    renderDisease();
  }

  function renderRegional() {
    const regional = mode.value === "regional";
    const method = get("guide-method");
    const sources = get("guide-sources");
    method.textContent = regional
      ? "2022 USDA acreage for 14 Western New York and Finger Lakes counties. County values withheld by USDA are excluded."
      : "Examples from Cornell growing guides and New York crop records.";
    sources.replaceChildren();
    list.replaceChildren();
    const rows = regional ? agriculture?.crops : agriculture?.garden;
    if (!rows) {
      count.textContent = agriculture === null ? "Regional crop records are unavailable." : "Loading regional crop records…";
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
    count.textContent = matches ? `${matches} of ${rows.length} crop entries` : "No crops match that search.";
  }

  function render() {
    const educational = mode.value !== "supported";
    get("guide-plant-field").hidden = get("guide-condition-field").hidden = educational;
    get("guide-search-field").hidden = !educational;
    records.hidden = !educational;
    const visible = () => !get("crop-guide").hidden;
    if (!healthRequest) {
      healthRequest = readLocal("field-notes.json").then((notes) => {
        health = notes;
        if (!visible()) return;
        if (mode.value === "supported") renderPlant();
        else renderRegional();
      });
    }
    if (educational) {
      reference.hidden = true;
      if (!agricultureRequest) {
        agricultureRequest = readLocal("crop-guide.json").then((guide) => {
          agriculture = guide;
          if (visible() && mode.value !== "supported") renderRegional();
        });
      }
      renderRegional();
    } else {
      renderPlant();
    }
  }

  mode.addEventListener("change", render);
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
        mode.value = "supported";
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
