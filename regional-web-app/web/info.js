import { element, title } from "./format.js";

const number = new Intl.NumberFormat();
const percent = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 2 });

export function showModelInfo(catalog, model, ready) {
  const get = (id) => document.getElementById(id);
  const entries = Object.entries(catalog);
  const classCount = entries.reduce((count, [, conditions]) => count + conditions.length, 0);
  get("model-facts").textContent = `${entries.length} crops · ${classCount} crop–condition labels`;
  const classes = get("model-class-list");
  classes.replaceChildren();
  for (const [crop, conditions] of entries) {
    const item = element("li");
    item.append(element("strong", title(crop)), element("p", [...conditions].sort().map(title).join(", ")));
    classes.append(item);
  }
  get("model-classes").hidden = false;
  get("model-download").hidden = !ready;
  if (!model) return;

  const specs = get("model-specs");
  specs.replaceChildren();
  const policy = model.inference_policy === "d4_probability_mean" ? "Average of eight rotated and reflected views" : model.inference_policy;
  const preprocessing = model.preprocessing === "exif_rgb_letterbox_bilinear_v1"
    ? "EXIF orientation, RGB, bilinear resizing with padding, training-set normalization" : model.preprocessing;
  const augmentation = model.augmentation === "dihedral_capture"
    ? "Rotations, reflections, color variation and simulated detail loss" : model.augmentation;
  const duration = Number.isFinite(model.refinement_minutes) ? ` (about ${model.refinement_minutes} min for all epochs)` : "";
  const values = [
    ["Version", `${model.version} · ${model.recipe}`],
    ["Architecture", `${model.architecture} · ${model.channels.join(", ")} channels by stage`],
    ["Framework", "PyTorch · local CPU inference"],
    ["Checkpoint", `${number.format(model.parameter_count)} parameters · ${(model.file_size / 1048576).toFixed(2)} MiB`],
    ["Image input", `${model.input_size} × ${model.input_size} pixels`],
    ["Preprocessing", preprocessing],
    ["Scoring", policy],
    ["Training dataset", `${model.dataset} · ${number.format(model.training_images)} training images`],
    ["Augmentation", augmentation],
    ["Refinement", `Continued from the project’s regional checkpoint for up to ${model.refinement_epochs} epochs${duration}. Selected epoch ${model.selected_epoch}.`],
  ];
  for (const [name, value] of values) specs.append(element("dt", name), element("dd", value));
  const metrics = model.validation;
  if (metrics && Number.isFinite(metrics.accuracy) && Number.isFinite(metrics.macro_f1)) {
    const values = [
      `${percent.format(metrics.accuracy)} accuracy (${number.format(metrics.correct)} of ${number.format(metrics.sample_count)} photos)`,
      `macro F1 ${metrics.macro_f1.toFixed(4)}`,
    ];
    for (const [key, label] of [["weighted_f1", "weighted F1"], ["macro_precision", "macro precision"], ["macro_recall", "macro recall"]]) {
      if (Number.isFinite(metrics[key])) values.push(`${label} ${metrics[key].toFixed(4)}`);
    }
    get("model-validation").textContent = `Saved clean development validation · ${values.join(" · ")}.`;
    get("model-validation").hidden = false;
    get("model-test").hidden = false;
  }
}
