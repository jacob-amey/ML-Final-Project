"""Write the regional study's tables, figures, and reproducible handoff."""

import csv
from collections import defaultdict
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import atomic_json, sha256, utc_now, write_csv
from .model import LeafCNN


def read(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def report(root, frozen):
    artifact = root / "final"
    out = root / "reports"
    out.mkdir(exist_ok=True)
    freeze = read(artifact / "freeze.json")
    validation = read(artifact / "validation_metrics.json")
    test = read(artifact / "test_metrics.json")
    rule = read(artifact / "baseline_metrics.json")
    validation_rule = read(artifact / "validation_baseline_metrics.json")
    model = inspect.signature(LeafCNN).bind_partial(**read(artifact / "config.json")["model"])
    model.apply_defaults()
    model = model.arguments
    deployment = read(artifact / "inference_verification.json")
    benchmark = read(root / "benchmark.json")
    source = root / "experiments" / freeze["run"]
    comparison = []
    blight_comparison = []
    for experiment in sorted((root / "experiments").iterdir()):
        if not (experiment / "config.json").exists() or ".startup-failed-" in experiment.name:
            continue
        config = read(experiment / "config.json")
        status_file = experiment / "status.json"
        status = read(status_file) if status_file.exists() else {"state": "unavailable"}
        metrics_file = experiment / "validation_metrics.json"
        metrics = read(metrics_file) if metrics_file.exists() else {}
        per_class = metrics.get("per_class", [])
        rare = [row["f1"] for row in per_class if row["support"] < 20]
        comparison.append({
            "experiment": experiment.name, "state": status["state"], "selected": experiment.name == freeze["run"],
            "seed": config["seed"], "input_size": config["input_size"], "class_weight_power": config["class_weight_power"],
            "weight_decay": config["weight_decay"], "crop_loss_weight": config.get("crop_loss_weight", 0),
            "epochs": status.get("completed_epochs", ""), "validation_accuracy": metrics.get("accuracy", ""),
            "validation_macro_f1": metrics.get("macro_f1", ""), "validation_loss": metrics.get("loss", ""),
            "validation_rare_mean_f1": sum(rare) / len(rare) if rare else "",
            "validation_zero_recall_labels": sum(row["recall"] == 0 for row in per_class) if per_class else "",
            "training_seconds": status.get("training_seconds", ""), "dataset_fingerprint": config["regional_dataset"]["fingerprint"],
            "hypothesis": config["hypothesis"], "code_sha256": read(experiment / "environment.json")["source_fingerprint"]
            if (experiment / "environment.json").exists() else "",
            "checkpoint_sha256": sha256(experiment / "best_model.pt") if metrics and (experiment / "best_model.pt").exists() else "",
        })
        if metrics:
            predictions = csv_rows(experiment / "validation_predictions.csv")
            for crop in ("tomato", "potato"):
                for true, other in (("early", "late"), ("late", "early")):
                    selected_predictions = [row for row in predictions if row["actual_class"] == f"{crop}__{true}_blight"]
                    blight_comparison.append({
                        "experiment": experiment.name, "crop": crop, "actual_condition": true, "other_condition": other,
                        "actual_support": len(selected_predictions),
                        "confusions": sum(row["predicted_class"] == f"{crop}__{other}_blight" for row in selected_predictions),
                        "wrong_crop": sum(row["predicted_class"].split("__", 1)[0] != crop for row in selected_predictions),
                    })
    write_csv(out / "experiments.csv", comparison)
    write_csv(out / "blight_validation_comparison.csv", blight_comparison)
    np.save(out / "confusion_matrix.npy", np.array(test["confusion_matrix"], dtype=np.int32), allow_pickle=False)
    write_csv(out / "confusion_matrix.csv", [
        {"actual_class": label, **dict(zip(frozen["classes"], row))}
        for label, row in zip(frozen["classes"], test["confusion_matrix"], strict=True)])
    write_csv(out / "test_per_class.csv", test["per_class"])
    write_csv(out / "validation_per_class.csv", validation["per_class"])
    fields = ["count", "actual", "predicted"]
    write_csv(out / "test_top_confusions.csv", test["top_confusions"], fields)
    write_csv(out / "validation_top_confusions.csv", validation["top_confusions"], fields)

    from .data import split_rows
    manifest = {row["image_id"]: row for row in split_rows("test", frozen["root"])}
    sources = defaultdict(list)
    for row in csv_rows(artifact / "test_predictions.csv"):
        membership = manifest[row["image_id"]]
        if row["actual_class"] != membership["class_name"]:
            raise ValueError(f"Test prediction label differs from frozen membership: {row['image_id']}")
        sources[membership["source"] or membership["membership_origin"]].append(row)
    source_results = [
        {"source": label, "test_support": len(rows), "represented_classes": len({r["actual_class"] for r in rows}),
         "correct": sum(r["correct"] == "True" for r in rows),
         "accuracy": sum(r["correct"] == "True" for r in rows) / len(rows)}
        for label, rows in sorted(sources.items(), key=lambda item: (-len(item[1]), item[0]))
    ]
    write_csv(out / "test_by_source.csv", source_results)

    for split in ("validation", "test"):
        rows = csv_rows(artifact / f"{split}_predictions.csv")
        correct = [row for row in rows if row["correct"] == "True"]
        failures = sorted((row for row in rows if row["correct"] == "False"), key=lambda row: -float(row["score"]))
        write_csv(out / f"{split}_examples.csv", correct[:6] + failures[:12])

    history = csv_rows(source / "history.csv")
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    epochs = [int(row["epoch"]) for row in history]
    selected = read(source / "status.json")["best"]["epoch"]

    def series(ax, prefix, key, label):
        ax.plot(epochs, [float(row[f"{prefix}_{key}"]) for row in history], label=label)

    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    series(ax, "train", "loss", "Train objective")
    series(ax, "validation", "loss", "Validation cross-entropy")
    ax.axvline(selected, linestyle=":", color="gray", label="Selected epoch")
    ax.set(xlabel="Epoch", ylabel="Loss", title="Regional CNN training and validation loss")
    ax.legend()
    fig.savefig(figures / "loss.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for ax, key, label in zip(axes, ("accuracy", "macro_f1"), ("Accuracy", "Macro F1"), strict=True):
        series(ax, "train", key, "Train")
        series(ax, "validation", key, "Validation")
        ax.axvline(selected, linestyle=":", color="gray")
        ax.set(xlabel="Epoch", ylabel=label, title=label)
    axes[0].legend()
    fig.savefig(figures / "accuracy_and_f1.png", dpi=160)
    plt.close(fig)

    matrix = np.asarray(test["confusion_matrix"])
    row_ratios = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    heat = ax.imshow(row_ratios, cmap="magma", interpolation="nearest", vmin=0, vmax=1)
    ax.set(xlabel="Predicted class index", ylabel="Actual class index", title="Held-out test confusion matrix")
    fig.colorbar(heat, ax=ax, label="Share of images with that actual label")
    fig.savefig(figures / "test_confusion_matrix.png", dpi=180)
    plt.close(fig)

    p = read(artifact / "validation_policy_comparison.json")
    status = read(source / "status.json")
    coverage = [row for row in test["per_class"] if row["support"] >= 10]
    high = sorted(coverage, key=lambda row: (-row["f1"], row["class_name"]))[:5]
    low = sorted(coverage, key=lambda row: (row["f1"], row["class_name"]))[:5]
    source_environment = read(source / "environment.json")
    completed = sum(row["state"] == "complete" for row in comparison)
    baseline = next(row for row in comparison if row["experiment"] == "v2-baseline")
    baseline_trained_f1 = float(baseline["validation_macro_f1"])
    selected_train = history[selected - 1]
    data_audit = out / "dataset_audit.json"
    trained_seconds = sum(float(row["training_seconds"]) for row in comparison if row["training_seconds"])
    text = [
        "# Regional LeafCheck CNN report", "",
        f"Selected **{freeze['run']}**, epoch **{selected}**, using **{freeze['inference_policy']['name']}**.",
        f"The model contains **{read_checkpoint_count(artifact):,} trainable parameters**. The portable weights are {deployment['model_bytes']:,} bytes.",
        f"The dataset contains {sum(frozen['split_counts'].values()):,} photographs across 125 crop-condition classes. The split is "
        f"{frozen['split_counts']['train']:,} train, {frozen['split_counts']['val']:,} validation and {frozen['split_counts']['test']:,} test.",
        f"Hardware was {benchmark['hardware']['cpu']} with the {source_environment['device']} backend and "
        f"{benchmark['hardware'].get('physical_memory_bytes', 0) // 2**30} GiB unified memory. "
        f"{completed} full procedures completed. Their recorded trainer time is reflected in the experiment table. "
        f"All logged procedures with a recorded duration total {trained_seconds / 3600:.2f} hours. The selected training lasted {status['training_seconds'] / 3600:.2f} hours.",
        "", "## Metrics", "",
        "| Evaluation | Correct | Accuracy | Macro F1 | Weighted F1 | Macro precision | Macro recall |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metric in (("Validation, selected policy", validation), ("Held-out test", test)):
        text.append(f"| {name} | {metric['correct']:,}/{metric['sample_count']:,} | {metric['accuracy']:.4%} | {metric['macro_f1']:.6f} | "
                    f"{metric['weighted_f1']:.6f} | {metric['macro_precision']:.6f} | {metric['macro_recall']:.6f} |")
    text.append(f"| Held-out training-frequency rule | {rule['correct']:,}/{rule['sample_count']:,} | {rule['accuracy']:.4%} | {rule['macro_f1']:.6f} | — | — | — |")
    text.append(f"| Validation training-frequency rule | {validation_rule['correct']:,}/{validation_rule['sample_count']:,} | "
                f"{validation_rule['accuracy']:.4%} | {validation_rule['macro_f1']:.6f} | — | — | — |")
    text.extend([
        "", f"The rule always emits `{rule['predicted_class']}`. Balanced accuracy is {test['balanced_accuracy']:.6f}. "
        f"The test set has {test['wrong_crop_count']:,} wrong-crop predictions and {test['confident_errors_at_0_90']:,} wrong predictions with score ≥0.90. "
        f"Observed calibration error over 15 equal-width bins is {test['ece_15_bins']:.6f}. Scores are uncalibrated.",
        "", "## Selection and diagnosis", "",
        "| Training recipe | Single-view validation accuracy | Single-view validation macro F1 | Rare-class mean F1 |",
        "|---|---:|---:|---:|",
        *[f"| {row['experiment']} | {row['validation_accuracy']:.4%} | {row['validation_macro_f1']:.6f} | "
          f"{row['validation_rare_mean_f1']:.6f} |" for row in comparison if row["state"] == "complete"],
        "",
        f"The baseline validation macro F1 was {baseline_trained_f1:.6f}. The selected checkpoint's single-view result was "
        f"{p['policies']['single_view']['macro_f1']:.6f}, a change of {p['policies']['single_view']['macro_f1'] - baseline_trained_f1:+.6f}. "
        f"Eight-view scoring changed validation macro F1 by {p['macro_f1_gain']:+.6f}. "
        f"The selected policy's warm CPU forward-pass p95 was {p['latency']['policies'][freeze['inference_policy']['name']]['p95_ms']:.2f} ms.",
        f"At epoch {selected}, train and validation accuracy were {float(selected_train['train_accuracy']):.2%} and "
        f"{float(selected_train['validation_accuracy']):.2%}. The train-to-validation macro F1 gap was "
        f"{float(selected_train['train_macro_f1']) - float(selected_train['validation_macro_f1']):+.4f}. Use the learning curves and class supports to interpret this gap.",
        "", "The model uses a 3×3 stem, four residual stages with channel counts "
        f"{model['channels']}, batch normalization, ReLU, global average pooling, dropout {model['dropout']}, and a 125-logit head. "
        "Inputs are EXIF-corrected RGB and letterboxed. Normalization was fitted on training data. Random reflections, quarter turns, "
        "and small illumination changes were applied to training only. Standard PyTorch layers started with fresh weights.",
        "", "Best classes with at least 10 test images", "",
        *[f"- `{row['class_name']}` F1 {row['f1']:.4f}, support {row['support']}" for row in high],
        "", "Weakest classes with at least 10 test images", "",
        *[f"- `{row['class_name']}` F1 {row['f1']:.4f}, support {row['support']}" for row in low],
        "", "Largest test confusions", "",
        *[f"- `{row['actual']}` → `{row['predicted']}`, {row['count']} photos" for row in test["top_confusions"][:8]],
        "", "Test blight directions and wrong-crop counts", "",
        *[f"- {name.replace('_', ' ')} had {item['confusions']}/{item['support']} direct confusions and "
          f"{item['wrong_crop']} wrong-crop guesses." for name, item in test["blight_errors"].items()],
        "", "## Limits and local use", "",
        "Historical split membership overlaps the scope of previous LeafCheck evaluations. This study froze its own architecture, "
        "checkpoint, and policy before computing regional test predictions. Very small classes and unknown specimen IDs limit per-class conclusions. "
        "The release blends controlled and field photos from multiple regions. An independently labeled Western New York field collection is needed for local generalization claims.",
        "",
        *[f"The lowest-accuracy recorded source with at least 30 test photos was `{item['source']}` at "
          f"{item['correct']}/{item['test_support']} correct ({item['accuracy']:.2%}). "
          f"That source covers {item['represented_classes']} labels. Crop and condition mix also differ across sources."
          for item in sorted((item for item in source_results if item["test_support"] >= 30), key=lambda item: item["accuracy"])[:1]],
        "", "[Experiment results](experiments.csv) · [Per-class test results](test_per_class.csv) · "
        "[Test confusion matrix](figures/test_confusion_matrix.png) · [Training history](../final/history.csv) · "
        "[Inference verification](../final/inference_verification.json) · [Blight validation comparison](blight_validation_comparison.csv) · "
        "[Test by source](test_by_source.csv)",
    ])
    if data_audit.exists():
        text[-1] += " · [Dataset audit](dataset_audit.json)"
    (out / "final_report.md").write_text("\n".join(text) + "\n")

    # Small inference-only source copy. It can run without the research checkout or image release.
    runtime = artifact / "runtime" / "leafcheck"
    runtime.mkdir(parents=True, exist_ok=True)
    import PIL
    import torch
    for filename in ("__init__.py", "inference.py", "scoring.py", "model.py", "preprocessing.py"):
        shutil.copy2(Path(__file__).parent / filename, runtime / filename)
    (artifact / "requirements-inference.txt").write_text(f"torch=={torch.__version__}\nPillow=={PIL.__version__}\n")
    (artifact / "README.md").write_text(
        "# Regional CNN local inference\n\n"
        "Run this from the folder containing this README. Supply the path to a JPG or PNG photo.\n\n"
        "```sh\nPYTHONPATH=runtime python -m leafcheck.inference --artifact . /absolute/path/to/photo.jpg\n```\n\n"
        "`model.pt` is the selected deployment checkpoint. `last.pt` preserves the selected run's latest optimizer, scheduler, and RNG state. "
        "The score orders the 125 supported classes and remains uncalibrated.\n"
    )
    replay = subprocess.run(
        [sys.executable, "-m", "leafcheck.inference", "--artifact", ".", deployment["input_file"]],
        cwd=artifact, env={**os.environ, "PYTHONPATH": str(runtime.parent)},
        capture_output=True, text=True, check=True,
    )
    prediction = json.loads(replay.stdout)
    if prediction["label"] != deployment["prediction"]["label"] or abs(
        prediction["score"] - deployment["prediction"]["score"]
    ) > 1e-6:
        raise ValueError("Independent inference runtime prediction changed")
    atomic_json(artifact / "completion.json", {
        "completed_utc": utc_now(), "checkpoint_sha256": freeze["checkpoint_sha256"],
        "dataset_fingerprint": frozen["fingerprint"], "independent_cli_prediction": prediction,
        "test_metrics_sha256": sha256(artifact / "test_metrics.json"),
        "report_sha256": sha256(out / "final_report.md"),
    })


def read_checkpoint_count(artifact):
    import torch
    return torch.load(artifact / "model.pt", map_location="cpu", weights_only=True)["parameters"]
