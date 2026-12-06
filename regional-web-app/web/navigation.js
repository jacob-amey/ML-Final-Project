export function pageLink(page, params = {}) {
  const query = new URLSearchParams(params);
  return `#${page}${query.size ? `?${query}` : ""}`;
}

export function setupNavigation(activate) {
  const pages = new Map([...document.querySelectorAll("main > .page")].map((page) => [page.id, page]));
  const links = document.querySelectorAll("nav[aria-label='Main navigation'] a");
  let active = null;

  function showPage(focus) {
    const [hash, query] = location.hash.slice(1).split("?", 2);
    const route = hash === "diagnostics" ? "crop-guide" : hash;
    const name = pages.has(route) ? route : "home";
    const changed = active !== name;
    active = name;
    for (const [id, page] of pages) page.hidden = id !== name;
    for (const link of links) {
      if (link.hash === `#${name}`) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    const heading = pages.get(name).querySelector("h1");
    document.title = name === "home" ? "LeafCheck Regional" : `${heading.textContent} · LeafCheck`;
    activate(name, new URLSearchParams(query));
    if (focus && (changed || hash === "home")) {
      heading.focus({ preventScroll: true });
      window.scrollTo(0, 0);
    }
  }

  window.addEventListener("hashchange", () => showPage(true));
  document.querySelector(".skip-link").addEventListener("click", (event) => {
    event.preventDefault();
    pages.get(active).querySelector("h1").focus();
  });
  showPage(false);
}
