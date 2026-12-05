export function title(key) {
  return key.replaceAll("_", " ").replace(/^./, (char) => char.toUpperCase());
}

function element(tag, value) {
  const node = document.createElement(tag);
  node.textContent = value;
  return node;
}

export function resourceLink(source) {
  const link = element("a", source.name);
  link.href = source.url;
  return link;
}

export function setupGuide(onPlantSelected) {
  const guide = document.getElementById("guide");
  const guideLink = document.getElementById("guide-link");
  const mode = document.getElementById("guide-mode");
  const search = document.getElementById("guide-search");
  const count = document.getElementById("guide-count");
  const method = document.getElementById("guide-method");
  const list = document.getElementById("guide-list");
  const sources = document.getElementById("guide-sources");
  let catalog = null;
  let reference = null;

  function render() {
    const regional = mode.value === "regional";
    const referenceMode = regional || mode.value === "garden";
    method.hidden = !referenceMode;
    method.textContent = regional
      ? "2022 USDA data for Western New York and the Finger Lakes (14 counties). Reported acres exclude withheld values."
      : "Examples from Cornell’s growing guides and New York crop records.";
    sources.hidden = !referenceMode || !reference;
    list.replaceChildren();
    if (referenceMode ? !reference : !catalog) {
      count.textContent = referenceMode ? "The regional crop guide is unavailable." : "The model’s plant list is unavailable.";
      return;
    }

    const rows = referenceMode ? (regional ? reference.crops : reference.garden) : Object.keys(catalog).map((key) => ({
      name: title(key), plants: [key],
    }));
    const query = search.value.trim().toLowerCase();
    let matches = 0;
    const items = document.createDocumentFragment();
    for (const row of rows) {
      const supported = catalog ? row.plants.filter((plant) => Object.hasOwn(catalog, plant)) : [];
      const conditions = supported.flatMap((plant) => catalog[plant].map(title));
      if (query && ![row.name, row.note, ...conditions].join(" ").toLowerCase().includes(query)) continue;
      matches++;
      const item = document.createElement("li");
      const header = document.createElement("div");
      header.className = "guide-row";
      header.append(element("strong", row.name));
      if (referenceMode) {
        const coverage = !catalog ? "Model list unavailable" : supported.length ? "In model" : "Outside model coverage";
        header.append(element("span", coverage));
        item.append(header);
        const acreage = regional ? `${row.acres.toLocaleString()} reported acres${row.withheld ? ` · ${row.withheld} ${row.withheld === 1 ? "county" : "counties"} withheld` : ""}` : "";
        if (acreage) item.append(element("p", acreage));
        if (row.note) item.append(element("p", row.note));
        const source = element("p", "");
        source.append(resourceLink(reference.sources[row.source]));
        item.append(source);
      } else {
        const use = element("button", "Use plant");
        use.type = "button";
        use.className = "text-button";
        use.setAttribute("aria-label", `Use ${row.name} for this photo`);
        use.addEventListener("click", () => onPlantSelected(row.plants[0]));
        header.append(use);
        item.append(header, element("p", conditions.join(", ")));
      }
      items.append(item);
    }
    count.textContent = matches === 0 ? "No plants or conditions match that search." :
      `${matches} of ${rows.length} ${referenceMode ? "crop entries" : "plants supported by the model"}`;
    list.append(items);
  }

  let research;
  function loadReference() {
    research ??= fetch("crop-guide.json")
      .then((response) => response.ok ? response.json() : null)
      .catch(() => null)
      .then((data) => {
        reference = data;
        if (reference) {
          sources.append("Scope and growing seasons: ", resourceLink({
            name: "New York agricultural regions", url: "https://dol.ny.gov/new-york-state-geography",
          }), " · ", resourceLink(reference.sources.vegetable));
        }
        if (guide.open) render();
        return reference?.conditionNotes ?? {};
      });
    return research;
  }

  guideLink.addEventListener("click", () => { guide.open = true; });
  guide.addEventListener("toggle", () => {
    if (guide.open) {
      render();
      loadReference();
    }
  });
  if (location.hash === "#crop-guide") guide.open = true;
  search.addEventListener("input", render);
  mode.addEventListener("change", render);
  return {
    loadReference,
    setCatalog(value) {
      catalog = value;
      if (guide.open) render();
    },
  };
}
