"""Package a locked refinement decision and score its registered external confirmation."""

import csv
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from .common import atomic_json, sha256, utc_now, write_csv
from .inference import Predictor
from .preprocessing import image_tensor, prepare_pil
from .regional_refine import read, summarize


def bundle(root, original, decision, results):
    final = root / "final"
    final.mkdir(exist_ok=True)
    freeze_path = final / "freeze.json"
    if freeze_path.exists():
        freeze = read(freeze_path)
        if sha256(final / "model.pt") != freeze["checkpoint_sha256"] or decision["selected"] != freeze["selected"]:
            raise ValueError("Existing regional refinement freeze differs")
        return final
    selected = decision["selected"]
    run = original if selected == "original" else root / "experiments" / selected
    source = run / ("model.pt" if selected == "original" else "best_model.pt")
    if sha256(source) != results[selected]["checkpoint_sha256"]:
        raise ValueError("Selected model changed after validation")
    shutil.copy2(source, final / "model.pt")
    for name in ("class_to_idx.json", "preprocessing.json", "config.json", "last.pt", "history.csv"):
        shutil.copy2(run / name, final / name)
    runtime = final / "runtime" / "leafcheck"
    runtime.mkdir(parents=True, exist_ok=True)
    for name in ("__init__.py", "inference.py", "model.py", "preprocessing.py", "scoring.py"):
        shutil.copy2(Path(__file__).parent / name, runtime / name)
    policy = {**read(original / "freeze.json")["inference_policy"],
              "temperature": decision["calibration"]["deployed_temperature"]}
    validation = results[selected]["clean"]
    freeze = {
        "selected": selected, "frozen_utc": utc_now(), "model_version": "leafcheck125-regional-v1",
        "checkpoint_sha256": sha256(final / "model.pt"), "dataset_fingerprint": read(original / "freeze.json")["dataset_fingerprint"],
        "inference_policy": policy, "protocol_sha256": sha256(root / "protocol.json"),
        "decision_sha256": sha256(root / "decision.json"),
        "deployment_validation": {key: validation[key] for key in ("accuracy", "macro_f1", "loss", "sample_count", "correct")},
        "historical_test": "Previously exposed and excluded from this refinement.",
        "score_calibration": decision["calibration"],
    }
    files = ("model.pt", "last.pt", "class_to_idx.json", "preprocessing.json", "config.json")
    hashes = {name: sha256(final / name) for name in files}
    hashes.update({path.relative_to(final).as_posix(): sha256(path) for path in runtime.glob("*.py")})
    atomic_json(final / "artifact.json", {**freeze, "files": hashes})
    atomic_json(freeze_path, freeze)
    return final


@torch.inference_mode()
def profile(directory, image, policy=None):
    start = time.perf_counter()
    predictor = Predictor(directory, load_evaluation=False)
    if policy is not None:
        from .scoring import PredictionScores
        predictor.scoring_model = PredictionScores(predictor.model, policy).eval()
    load = time.perf_counter() - start
    for _ in range(3):
        predictor.predict(image)
    timers = []
    for _ in range(25):
        prediction = predictor.predict(image)
        timers.append(prediction["elapsed_ms"])
    import resource
    return {
        "device": "CPU", "torch_threads": torch.get_num_threads(), "samples": len(timers),
        "model_bytes": predictor.path.stat().st_size, "parameters": predictor.metadata["parameters"],
        "load_ms": load * 1000, "p50_ms": float(np.median(timers)), "p95_ms": float(np.percentile(timers, 95)),
        "sequential_images_per_second": 1000 / float(np.mean(timers)),
        "process_peak_rss_macos_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "label": prediction["label"], "score": prediction["score"],
        "scope": "batch-one file decode, EXIF/RGB/resize/normalization, forward and softmax, warm process",
    }


def external(root, original, final, frozen):
    field = root / "field"
    manifest = field / "manifest.csv"
    if not (field / "field_freeze.json").exists():
        return None
    field_id = read(field / "field_freeze.json")
    if sha256(manifest) != field_id["manifest_sha256"] or field_id["dataset_fingerprint"] != frozen["fingerprint"]:
        raise ValueError("External cohort changed")
    summary_file = root / "field_results.json"
    if summary_file.exists():
        receipt = read(summary_file)
        if (receipt["cohort"] != field_id or receipt["deployment_freeze_sha256"] != sha256(final / "freeze.json")
                or receipt["predictions_sha256"] != sha256(root / "field_predictions.csv")):
            raise ValueError("External field result receipt mismatch")
        return receipt["models"]
    with manifest.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["status"] == "included"]
    result, records = {}, []
    for name, path in (("original", original), ("selected", final)):
        p = Predictor(path, load_evaluation=False)
        z, y = [], []
        for row in rows:
            source = field / row["path"]
            if sha256(source) != row["sha256"]:
                raise ValueError("External photo changed")
            y.append(frozen["class_to_idx"][row["class_name"]])
            z.append(p.logits(source).numpy()[0])
        z, y = np.array(z), np.array(y)
        prediction = z.argmax(1)
        stats = summarize(z, y, p.classes)
        represented = [row for row in stats["per_class"] if row["support"]]
        result[name] = {**stats, "macro_f1_represented_labels": sum(row["f1"] for row in represented) / len(represented),
                        "represented_labels": represented, "eligible_outputs": len(p.classes)}
        records.extend({"model": name, "image_sha256": item["sha256"], "publisher_path": item["source_locator"],
                        "actual": item["class_name"], "predicted": p.classes[index],
                        "correct": p.classes[index] == item["class_name"]}
                       for item, index in zip(rows, prediction, strict=True))
    write_csv(root / "field_predictions.csv", records)
    atomic_json(summary_file, {
        "cohort": field_id, "models": result, "evaluated_utc": utc_now(),
        "deployment_freeze_sha256": sha256(final / "freeze.json"),
        "predictions_sha256": sha256(root / "field_predictions.csv"),
    })
    return result


def diagnostics(root, original, frozen, cache, predicted=None):
    if predicted is None:
        z = np.load(root / "scores/original/clean.npy", allow_pickle=False)
        predicted = z.argmax(1)
    correct = predicted == cache.labels
    classes = frozen["classes"]
    choices = []
    for name in ("bell_pepper__bacterial_spot", "rice__leaf_blast", "soybean__diabrotica_speciosa", "tomato__late_blight"):
        label = classes.index(name)
        for outcome in (False, True):
            sample = np.flatnonzero((cache.labels == label) & (correct == outcome))
            if sample.size:
                choices.append(int(sample[0]))
    p = Predictor(original, load_evaluation=False)
    sheet = Image.new("RGB", (810, 220 * len(choices)), "white")
    draw = ImageDraw.Draw(sheet)
    records = []
    for i, index in enumerate(choices):
        row = cache.rows[index]
        path = Path(frozen["root"]) / row["output_relative_path"]
        with Image.open(path) as source:
            image = prepare_pil(source, 176)
        x = image_tensor(path, p.spec)
        # This CNN uses global average pooling followed by a linear classifier.
        # At evaluation dropout is inactive. The class weights yield the single-view CAM.
        with torch.inference_mode():
            maps = p.model.features(x)
            linear = p.model.classifier[-1]
            def overlay(target):
                activation = (maps[0] * linear.weight[target, :, None, None]).sum(0).relu()
                activation /= max(activation.max().item(), 1e-8)
                alpha = Image.fromarray((activation.numpy() * 160).astype(np.uint8)).resize(image.size)
                return Image.composite(Image.new("RGB", image.size, "#ff4a14"), image, alpha)
            panels = (image, overlay(predicted[index]), overlay(cache.labels[index]))
        draw.text((8, i * 220 + 4), f"{classes[cache.labels[index]]} -> {classes[predicted[index]]}", fill="black")
        for j, (label, img) in enumerate(zip(("Image", "Predicted-label CAM", "Reference-label CAM"), panels, strict=True)):
            sheet.paste(img, (270 * j, i * 220 + 22))
            draw.text((270 * j + 4, i * 220 + 202), label, fill="black")
        records.append({"image_id": row["image_id"], "actual": classes[cache.labels[index]],
                        "predicted": classes[predicted[index]], "path": row["output_relative_path"]})
    sheet.save(root / "validation_examples.jpg", quality=90)
    write_csv(root / "validation_examples.csv", records)


def figures(root, results, calibration_data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    target = root / "figures"
    target.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for name in results:
        if name == "original":
            continue
        with (root / "experiments" / name / "history.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        epochs = [int(row["epoch"]) for row in rows]
        axes[0, 0].plot(epochs, [float(row["train_loss"]) for row in rows], label=name)
        axes[0, 1].plot(epochs, [float(row["validation_loss"]) for row in rows], label=name)
        axes[1, 0].plot(epochs, [float(row["validation_accuracy"]) for row in rows], label=name)
        axes[1, 1].plot(epochs, [float(row["validation_macro_f1"]) for row in rows], label=name)
    titles = ("Training loss", "Validation loss, single view", "Validation accuracy, single view", "Validation macro F1, single view")
    for ax, title in zip(axes.flat, titles, strict=True):
        ax.set(xlabel="Continuation epoch", title=title)
        ax.legend(fontsize=8)
    fig.savefig(target / "continuation_curves.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
    ax.plot([0, 1], [0, 1], linestyle=":", color="gray")
    for key in ("raw", "calibrated"):
        r = calibration_data[key]["reliability"]
        ax.plot([row["mean_confidence"] for row in r], [row["accuracy"] for row in r], marker="o", label=key)
    ax.set(title="Calibration assessment on disjoint validation groups", xlabel="Mean top score", ylabel="Observed accuracy",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    fig.savefig(target / "reliability.png", dpi=150)
    plt.close(fig)


def nonplant_probes(artifact):
    model = Predictor(artifact, load_evaluation=False)
    rng = np.random.default_rng(434)
    flat = np.full((224, 224, 3), 128, np.uint8)
    gradient = np.broadcast_to(np.arange(224, dtype=np.uint8)[None, :, None], flat.shape)
    images = {"gray": flat, "gradient": gradient, "noise": rng.integers(0, 256, flat.shape, dtype=np.uint8)}
    answers = []
    with tempfile.TemporaryDirectory(prefix="leafcheck-nonplant-") as temp:
        path = Path(temp) / "probe.png"
        for kind, image in images.items():
            Image.fromarray(image).save(path)
            row = model.predict(path)
            answers.append({"probe": kind, "label": row["label"], "top_score": row["score"]})
    return answers


def report(root, original, final, frozen, cache, results, decision, external_results):
    benchmark_path = root / "benchmarks.json"
    if benchmark_path.exists():
        profiles = read(benchmark_path)
    else:
        image = Path(frozen["root"]) / cache.rows[0]["output_relative_path"]
        profiles = {"original": profile(original, image), "selected": profile(final, image)}
        atomic_json(benchmark_path, profiles)
    keep = decision["selected"]
    baseline, selected = (results[name]["clean"] for name in ("original", keep))
    calibrated = decision["calibration"]
    figures(root, results, calibrated)
    controls = {name: nonplant_probes(path) for name, path in (("original", original), ("selected", final))}
    atomic_json(root / "nonplant_probes.json", controls)
    rows = []
    keys = ("accuracy", "macro_f1", "weighted_f1", "balanced_accuracy", "macro_precision", "macro_recall", "crop_accuracy",
            "joint_condition_accuracy", "condition_accuracy_given_correct_crop", "top3", "worst_f1", "rare_f1")
    for key in keys:
        rows.append((key, baseline[key], selected[key]))
    rows.append(("stress_mean_macro_f1", results["original"]["stress_mean_macro_f1"], results[keep]["stress_mean_macro_f1"]))
    rows.extend((key, profiles["original"][key], profiles["selected"][key]) for key in (
        "parameters", "model_bytes", "p95_ms", "sequential_images_per_second", "load_ms"))
    write_csv(root / "before_after.csv", [{"metric": key, "original": a, "selected": b, "change": b - a} for key, a, b in rows])
    matrix = np.asarray(selected["confusion_matrix"])
    per_class = [{**new, "original_f1": old["f1"], "delta_f1": new["f1"] - old["f1"],
                  "original_recall": old["recall"], "false_positives": int(matrix[:, i].sum() - matrix[i, i]),
                  "false_negatives": int(matrix[i].sum() - matrix[i, i])}
                 for i, (old, new) in enumerate(zip(baseline["per_class"], selected["per_class"], strict=True))]
    write_csv(root / "per_class_comparison.csv", per_class)
    atomic_json(root / "validation_confusion_matrix.json", {"class_order": frozen["classes"], "matrix": selected["confusion_matrix"]})
    lines = ["# Regional CNN refinement", "", f"Selected **{keep}** using the prospectively registered paired validation rule.",
             "All runs preserve 125 output classes, the frozen v2 split, EXIF/RGB/bilinear letterbox, and training-only normalization.",
             "The parent architecture is a randomly initialized residual CNN. The six-epoch continuations reuse only its project-trained weights.",
             "", "## Before and after on the same validation set", "",
             "| Metric | Original | Selected | Change |", "|---|---:|---:|---:|"]
    for key, a, b in rows:
        lines.append(f"| {key.replace('_',' ')} | {a:.6f} | {b:.6f} | {b-a:+.6f} |")
    lines.extend(["", "## Observed failure modes and experiments", "",
        f"The original model made {baseline['wrong_crop']} wrong-crop predictions and {baseline['same_crop_wrong_condition']} within-crop mistakes. "
        f"There were {baseline['healthy_to_disease_same_crop']} healthy-to-other errors and {baseline['disease_to_healthy_same_crop']} reverse errors within the correct crop.",
        f"The original model gave 0.90 or higher to {baseline['high_confidence_errors']} mistakes. The stress comparisons use the same {len(list(csv.DictReader((root/'stress_membership.csv').open()))):,} images before each synthetic transformation.",
        "I reviewed eight validation examples and their single-view class activation maps. "
        "The tomato late-blight mistake and the reference-class map both highlighted the lesion region. "
        "One correctly classified rice image also highlighted broad areas around a narrow leaf. "
        "The maps support further investigation of background and framing effects, with no controlled evidence identifying a cause for an individual error.",
        "Earlier stronger weighting reduced overall macro F1 with almost no rare-class benefit. The new crop objective tests whether probability summed across a crop can reduce wrong-crop errors. "
        "The capture-quality intervention uses moderate downsampling on a subset of training batches.",
        "", "| Experiment | Clean F1 | Stress F1 | Crop accuracy | Change in clean F1 | Training minutes | Promotable |",
        "|---|---:|---:|---:|---:|---:|---|"])
    for name, item in results.items():
        change = decision["candidates"].get(name)
        training_time = (f"{read(root / 'experiments' / name / 'status.json')['training_seconds'] / 60:.1f}" if change else "Parent run")
        lines.append(f"| {name} | {item['clean']['macro_f1']:.6f} | {item['stress_mean_macro_f1']:.6f} | "
                     f"{item['clean']['crop_accuracy']:.6f} | {item['clean']['macro_f1']-baseline['macro_f1']:+.6f} | "
                     f"{training_time} | {change['qualifies'] if change else 'Incumbent'} |")
    lines.extend(["", "Group-paired intervals accompany each candidate in [decision.json](decision.json). A validation gain alone does not establish independent field generalization.",
                  "", "### Largest validation class changes", "",
                  "These rankings include labels with limited support. Each support count is a count of photos.", "",
                  "| Class | Support | Original F1 | Selected F1 | Change |", "|---|---:|---:|---:|---:|"])
    class_changes = sorted((row for row in per_class if row["support"]), key=lambda row: row["delta_f1"])
    improved = [row for row in reversed(class_changes) if row["delta_f1"] > 0][:3]
    regressed = [row for row in class_changes if row["delta_f1"] < 0][:3]
    for row in improved + regressed:
        lines.append(f"| {row['class_name']} | {row['support']} | {row['original_f1']:.3f} | {row['f1']:.3f} | {row['delta_f1']:+.3f} |")
    zero_recall = [row["class_name"] for row in per_class if row["support"] and row["recall"] == 0]
    lines.extend(["", f"{len(zero_recall)} represented labels had zero validation recall: {', '.join(zero_recall) or 'none'}.",
                 "", "## Confidence", "",
                 f"Temperature {calibrated['fitted_temperature']:.5f} was fitted on {calibrated['fit_sample_count']} photos from disjoint capture groups. "
                 f"The assessment used {calibrated['assessment_sample_count']} photos. NLL changed from {calibrated['raw']['nll']:.6f} to {calibrated['calibrated']['nll']:.6f}, "
                 f"Brier from {calibrated['raw']['brier']:.6f} to {calibrated['calibrated']['brier']:.6f}, and ECE from {calibrated['raw']['ece']:.6f} to {calibrated['calibrated']['ece']:.6f}. "
                 f"Temperature was adopted: {calibrated['adopted']}. Temperature changes scores while preserving the ranking.",
                 "", "## External confirmation and limitations", "",
                 "The earlier regional test set was excluded from this refinement. Its already published results belong to the prior study."])
    if external_results:
        for name, item in external_results.items():
            correct_crop = item["sample_count"] - item["wrong_crop"]
            lines.append(f"- {name} scored {item['correct']}/{item['sample_count']} across the newly screened maize cohort "
                         f"with macro F1 {item['macro_f1_represented_labels']:.6f} across the represented classes. "
                         f"It identified the crop correctly in {correct_crop} photos and chose the wrong condition for {item['same_crop_wrong_condition']} of them.")
        lines.append("The external sample covers two maize conditions from one region. It supports a narrow comparison with all 125 predictions eligible, and its size limits conclusions about the 25 crops.")
    else:
        lines.append("The independently registered external cohort was unavailable at evaluation time. The matched validation and synthetic-stress results remain the available recognition evidence.")
    lines.extend(["", "Unknown capture identities, label ambiguities and differences in imaging sources remain. A local Western New York field collection would test geographic transfer. Scores do not diagnose disease or establish out-of-distribution detection.",
                  f"The three synthetic non-plant controls returned top scores from {min(x['top_score'] for x in controls['selected']):.3f} "
                  f"to {max(x['top_score'] for x in controls['selected']):.3f}. They are a sanity check with no estimate for photographic out-of-distribution detection.",
                  "", "[Per-class comparison](per_class_comparison.csv) · [Validation examples](validation_examples.jpg) · [Compute measurements](benchmarks.json) · [Dataset QA](../model-study/reports/dataset_audit.md)",
                  "[Learning curves](figures/continuation_curves.png) · [Confidence reliability](figures/reliability.png) · [Synthetic controls](nonplant_probes.json)",
                  "[Selected weights](final/model.pt) · [Resumable checkpoint](final/last.pt) · [Configuration](final/config.json) · [Reproduction commands](README.md)",
                  "", "[Temperature scaling](https://proceedings.mlr.press/v70/guo17a.html) · [Common-corruption evaluation](https://arxiv.org/abs/1903.12261) · [FieldMaizeLeaf-8 data record](https://zenodo.org/records/22162541)"])
    (root / "REFINEMENT_REPORT.md").write_text("\n".join(lines) + "\n")
    (final / "README.md").write_text(
        "# Local regional prediction\n\n"
        "Use Python 3.14, PyTorch 2.15.0, and Pillow 13.0.0. Run from this folder.\n\n"
        "```sh\nPYTHONPATH=runtime python -m leafcheck.inference --artifact . /absolute/path/to/photo.jpg\n```\n"
    )
    atomic_json(root / "completion.json", {"completed_utc": utc_now(), "selected": keep, "checkpoint_sha256": sha256(final / "model.pt"),
                                        "report_sha256": sha256(root / "REFINEMENT_REPORT.md"), "field_confirmation": bool(external_results)})
