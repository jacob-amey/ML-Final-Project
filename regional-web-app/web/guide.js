import { element, link, matchesSearch, title } from "./format.js";
import { pageLink } from "./navigation.js";

export function diagnosticLink(crop, condition) {
  return link("Diagnostics", pageLink("diagnostics", { crop, condition }));
}

export function guideLink(crop) {
  return link("Crop Guide", pageLink("crop-guide", { crop }));
}

export function setupReference(onPlantSelected) {
  const get = (id) => document.getElementById(id);
  const guideMode = get("guide-mode");
  const guideSearch = get("guide-search");
  const guideList = get("guide-list");
  const diagnosticCrop = get("diagnostics-crop");
  const diagnosticSearch = get("diagnostics-search");
  const diagnosticList = get("diagnostics-list");
  let selectedCondition = null;
  let catalog = null;
  let agriculture = null;
  let health = null;

  function conditionNote(crop, condition) {
    return health?.conditions[`${crop}__${condition}`] ?? (condition === "healthy" ? health?.healthy : null);
  }

  function addSource(parent, data, key) {
    const source = data?.sources[key];
    if (source) {
      const paragraph = element("p");
      paragraph.append(link(source.name, source.url));
      parent.append(paragraph);
    }
  }

  function renderGuide() {
    const regional = guideMode.value === "regional";
    const educational = regional || guideMode.value === "garden";
    const method = get("guide-method");
    const sources = get("guide-sources");
    const count = get("guide-count");
    method.hidden = !educational;
    method.textContent = regional
      ? "2022 USDA acreage for 14 Western New York and Finger Lakes counties. County values withheld by USDA are excluded."
      : "Examples from Cornell growing guides and New York crop records.";
    sources.hidden = !educational || !agriculture;
    sources.replaceChildren();
    if (!sources.hidden) {
      const source = agriculture.sources[regional ? "field" : "vegetable"];
      sources.append(link(source.name, source.url));
    }
    guideList.replaceChildren();
    const rows = educational ? agriculture?.[regional ? "crops" : "garden"] :
      catalog && Object.keys(catalog).sort().map((key) => ({ name: title(key), plants: [key] }));
    if (!rows) {
      count.textContent = educational ? "Regional crop records are currently unavailable." :
        "The supported crop list appears when LeafCheck connects.";
      return;
    }

    let matches = 0;
    for (const row of rows) {
      const supported = row.plants.filter((plant) => catalog && Object.hasOwn(catalog, plant));
      const traits = supported.flatMap((plant) => [
        health?.crops[plant]?.scientific,
        ...catalog[plant].flatMap((condition) => [title(condition), conditionNote(plant, condition)?.signs]),
      ]);
      if (!matchesSearch(guideSearch.value, [row.name, row.note, ...traits])) continue;
      matches++;
      const item = element("li");
      if (educational) {
        const header = element("div");
        header.className = "guide-row";
        const coverage = !catalog ? "Model list unavailable" : supported.length ? "Model coverage" : "Outside model coverage";
        header.append(element("strong", row.name), element("span", coverage));
        item.append(header);
        if (regional) {
          const withheld = row.withheld ? ` · ${row.withheld} ${row.withheld === 1 ? "county" : "counties"} withheld` : "";
          item.append(element("p", `${row.acres.toLocaleString()} reported acres${withheld}`));
        }
        if (row.note) item.append(element("p", row.note));
        addSource(item, agriculture, row.source);
        for (const plant of supported) {
          const paragraph = element("p");
          paragraph.append(link(`${title(plant)} in the Crop Guide`, pageLink("crop-guide", { crop: plant })));
          item.append(paragraph);
        }
      } else {
        const [plant] = supported;
        const facts = health?.crops[plant];
        const details = element("details");
        details.id = `guide-${plant}`;
        const summary = element("summary", row.name);
        if (facts?.scientific) {
          summary.append(" · ", element("i", facts.scientific));
        }
        details.append(summary);
        const classes = element("p");
        classes.className = "guide-tags";
        for (const condition of [...catalog[plant]].sort()) {
          classes.append(link(title(condition), pageLink("diagnostics", { crop: plant, condition })));
        }
        details.append(classes);
        if (facts) {
          details.append(element("p", facts.description), element("p", facts.regional));
          addSource(details, health, facts.regionalSource);
          if (facts.care) details.append(element("p", facts.care));
          if (facts.careSource !== facts.regionalSource) addSource(details, health, facts.careSource);
        }
        const use = element("button", `Use ${row.name} for a scan`);
        use.type = "button";
        use.className = "text-button";
        use.addEventListener("click", () => onPlantSelected(plant));
        details.append(use);
        item.append(details);
      }
      guideList.append(item);
    }
    count.textContent = matches
      ? `${matches} of ${rows.length} ${educational ? "crop entries" : "model-supported crops"}`
      : "No crops, conditions or symptoms match that search.";
  }

  function renderDiagnostics() {
    const count = get("diagnostics-count");
    diagnosticList.replaceChildren();
    if (!catalog) {
      count.textContent = "The model’s condition list appears when LeafCheck connects.";
      return;
    }
    let matches = 0;
    for (const crop of Object.keys(catalog).sort()) {
      if (diagnosticCrop.value && diagnosticCrop.value !== crop) continue;
      for (const condition of [...catalog[crop]].sort()) {
        if (selectedCondition && selectedCondition !== condition) continue;
        const content = conditionNote(crop, condition);
        if (!matchesSearch(diagnosticSearch.value,
          [title(crop), title(condition), content?.signs, content?.what])) continue;
        matches++;
        const item = element("li");
        const details = element("details");
        details.open = Boolean(selectedCondition);
        details.append(element("summary", `${title(condition)} · ${title(crop)}`));
        if (content) {
          for (const [key, heading] of [
            ["what", "About this condition"], ["signs", "What to look for"],
            ["context", "Disease context"], ["respond", "Next steps"], ["prevent", "Prevention"],
          ]) {
            if (!content[key]) continue;
            const paragraph = element("p");
            paragraph.append(element("strong", heading), " · ", content[key]);
            details.append(paragraph);
          }
          addSource(details, health, content.source);
        } else {
          details.append(element("p", "Use the crop-specific reference or contact Extension to identify this condition."));
          addSource(details, health, health?.crops[crop]?.diagnosticSource);
        }
        const paragraph = element("p");
        paragraph.append(guideLink(crop));
        details.append(paragraph);
        item.append(details);
        diagnosticList.append(item);
      }
    }
    count.textContent = matches ? `${matches} ${matches === 1 ? "condition" : "conditions"}` :
      "No conditions or symptoms match those filters.";
  }

  async function readLocal(file) {
    try {
      const response = await fetch(file);
      return response.ok ? await response.json() : null;
    } catch {
      return null;
    }
  }

  const dataReady = Promise.all([readLocal("crop-guide.json"), readLocal("field-notes.json")]).then(([guide, notes]) => {
    agriculture = guide;
    health = notes;
  });

  function show(page, params) {
    function draw() {
      const crop = params.get("crop");
      if (page === "crop-guide") {
        if (crop && catalog && Object.hasOwn(catalog, crop)) {
          guideMode.value = "supported";
          guideSearch.value = title(crop);
        }
        renderGuide();
        if (crop) {
          const details = document.getElementById(`guide-${crop}`);
          if (details) details.open = true;
        }
      }
      if (page === "diagnostics") {
        if (crop && catalog && Object.hasOwn(catalog, crop)) {
          diagnosticCrop.value = crop;
          selectedCondition = catalog[crop].includes(params.get("condition")) ? params.get("condition") : null;
          diagnosticSearch.value = selectedCondition ? title(selectedCondition) : "";
        }
        renderDiagnostics();
      }
    }
    draw();
    dataReady.then(() => {
      if (!get(page)?.hidden) {
        if (page === "crop-guide") {
          renderGuide();
          const details = document.getElementById(`guide-${params.get("crop")}`);
          if (details) details.open = true;
        }
        if (page === "diagnostics") renderDiagnostics();
      }
    });
  }

  guideMode.addEventListener("change", renderGuide);
  guideSearch.addEventListener("input", renderGuide);
  diagnosticCrop.addEventListener("change", () => {
    if (selectedCondition) diagnosticSearch.value = "";
    selectedCondition = null;
    renderDiagnostics();
  });
  diagnosticSearch.addEventListener("input", () => {
    selectedCondition = null;
    renderDiagnostics();
  });

  return {
    show,
    setCatalog(value) {
      catalog = value;
      const selection = diagnosticCrop.value;
      const plants = Object.keys(catalog).sort();
      diagnosticCrop.replaceChildren(new Option("All supported crops", ""),
        ...plants.map((crop) => new Option(title(crop), crop)));
      if (plants.includes(selection)) diagnosticCrop.value = selection;
    },
    async summary(crop, condition) {
      await dataReady;
      return conditionNote(crop, condition);
    },
  };
}
