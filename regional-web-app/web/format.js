export function title(key) {
  return key.replaceAll("_", " ").replace(/^./, (char) => char.toUpperCase());
}

export function percent(score) {
  if (score > 0 && score < 0.0005) return "<0.05%";
  if (score > 0.9995 && score < 1) return ">99.95%";
  return `${(score * 100).toFixed(1)}%`;
}

export function element(tag, value) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  return node;
}

export function link(label, href) {
  const node = element("a", label);
  node.href = href;
  return node;
}

export function matchesSearch(query, values) {
  const normalize = (value) => value.toLowerCase().replace(/[_-]/g, " ");
  const text = normalize(values.filter(Boolean).join(" "));
  return normalize(query.trim()).split(/\s+/).every((word) => text.includes(word));
}
