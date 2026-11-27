"""Verify and compare the registered scratch rice pilots on development data."""

import argparse
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path

import numpy as np
import torch

from .common import ROOT, atomic_json, metrics_from_matrix, sha256, utc_now, write_csv
from .data import PixelCache, release
from .inference import Predictor
from .scoring import PredictionScores
from .train import device_for, evaluate
from .upload_study import ARTIFACT, read


PLAN = ROOT / "configs/leafcheck_rice_field_study_v1.json"
ARMS = ("matched_repeat", "new_field")
POLICY = {"name": "d4_probability_mean"}


def study_paths(run, plan):
    control = plan.get("completed_control")
    if control is None:
        return {arm: run / arm for arm in ARMS}
    return {"paddy_only": ROOT / control["run"] / "new_field", "new_field": run / "new_field"}


def training_registry(spec, frozen):
    path = ROOT / spec["path"]
    if sha256(path) != spec["sha256"]:
        raise ValueError("Changed registered training membership")
    record = read(path)
    if record["base_fingerprint"] != frozen["fingerprint"]:
        raise ValueError("Changed base dataset for training")
    return record


def verify_inputs(plan, frozen):
    training = training_registry(plan["training"], frozen)
    path = ROOT / plan["validation"]["path"]
    if sha256(path) != plan["validation"]["sha256"]:
        raise ValueError("Changed registered validation membership")
    validation = read(path)
    if validation["base_fingerprint"] != frozen["fingerprint"]:
        raise ValueError("Changed base dataset for validation")
    rows = validation["records"]
    ids = {row["sha256"] for row in rows}
    if (len(ids) != len(rows) or ids.intersection(row["sha256"] for row in training["members"])
            or set(row["source"] for row in rows) != {"hasan", "banglarice"}
            or validation["training_sha256"] != plan.get("validation_original_training_sha256", plan["training"]["sha256"])):
        raise ValueError("Validation membership overlaps or disagrees with the study")
    for row in rows:
        if sha256(ROOT / row["path"]) != row["sha256"]:
            raise ValueError(f"Validation photo changed: {row['member']}")
    return training, rows


def receipt(folder, config, dataset, count, plan):
    actual = read(folder / "config.json")
    state = read(folder / "status.json")
    if (config != actual or state["state"] != "complete" or not state["checkpoint_reload_verified"]
            or state["completed_epochs"] != plan["epochs"]
            or state["total_steps"] != plan["epochs"] * math.ceil(count / config["batch_size"])
            or read(folder / "dataset.json")["fingerprint"] != dataset):
        raise ValueError(f"Incomplete or mismatched run at {folder}")
    return state


def field_score(predictor, rows, eligible_classes=None):
    by_source = defaultdict(list)
    for row in rows:
        output = predictor.predict(ROOT / row["path"])
        predicted = output["label"]
        details = {}
        if eligible_classes is not None:
            details["automatic_label"] = predicted
            predicted = max(eligible_classes, key=output["class_scores"].__getitem__)
        by_source[row["source"]].append(dict(
            row, predicted=predicted, score=output["class_scores"][predicted],
            correct=predicted == row["class_name"], wrong_crop=not predicted.startswith("rice__"),
            **details))
    result = {}
    for source, members in by_source.items():
        positions = {cls: i for i, cls in enumerate(predictor.classes)}
        matrix = np.zeros((len(positions), len(positions)), dtype=np.int64)
        for row in members:
            matrix[positions[row["class_name"]], positions[row["predicted"]]] += 1
        metrics = metrics_from_matrix(matrix, predictor.classes)
        represented = [v for v in metrics["per_class"] if v["support"]]
        group_support = Counter(row["group"] for row in members)
        group_correct = Counter(row["group"] for row in members if row["correct"])
        result[source] = {
            "correct": metrics["correct"], "support": metrics["sample_count"], "accuracy": metrics["accuracy"],
            "macro_f1": float(np.mean([v["f1"] for v in represented])), "represented_classes": represented,
            "wrong_crop": sum(row["wrong_crop"] for row in members),
            "equal_group_accuracy": sum(group_correct[group] / n for group, n in group_support.items()) / len(group_support),
            "predicted_crops": Counter(row["predicted"].split("__")[0] for row in members),
            "capture_group_support": group_support,
        }
    return result, [row for members in by_source.values() for row in members]


def compare(run, output, plan_path=PLAN):
    output.mkdir(parents=True, exist_ok=True)
    target = output / "result.json"
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(4)
    device = device_for("auto")
    frozen, plan = release(), read(plan_path)
    training, rows = verify_inputs(plan, frozen)
    if sha256(ARTIFACT / "model.pt") != plan["reference_sha256"]:
        raise ValueError("The current deployment differs from the protocol")
    cached = PixelCache("val", plan["input_size"], frozen)
    arm_paths = study_paths(run, plan)
    control_name, candidate_name = arm_paths
    configs = {name: read(ROOT / plan["configs"][name]) for name in arm_paths}
    shared = [{k: v for k, v in config.items() if k not in {"experiment", "training_addition"}}
              for config in configs.values()]
    if shared[0] != shared[1]:
        raise ValueError("Arm configurations mismatch outside the registered intervention")
    receipts = {}
    paths = {"deployed": ARTIFACT}
    control = plan.get("completed_control")
    for arm, folder in arm_paths.items():
        spec = plan["training"]
        expected_arm = arm
        checkpoint = folder / "best_model.pt"
        if control and arm == control_name:
            spec = control["training"]
            expected_arm = "new_field"
            previous = training_registry(spec, frozen)["members"]
            if [row["class_name"] for row in previous] != [row["class_name"] for row in training["members"]]:
                raise ValueError("Arm label exposure or suffix order differs")
            if sha256(checkpoint) != control["checkpoint_sha256"]:
                raise ValueError("The registered control checkpoint changed")
        options = configs[arm]["training_addition"]
        if options != {"arm": expected_arm, "sha256": spec["sha256"], "manifest": spec["path"]}:
            raise ValueError("Registered training addition mismatch")
        receipts[arm] = receipt(folder, configs[arm], frozen["fingerprint"], 59008 + len(training["members"]), plan)
        paths[arm] = checkpoint

    results, exact_counts = {}, {}
    for name, path in paths.items():
        predictor = Predictor(path, device)
        if predictor.classes != frozen["classes"]:
            raise ValueError(f"Changed class ordering for {name}")
        predictor.scoring_model = PredictionScores(predictor.model, POLICY).to(device).eval()
        recorded = None
        validation_evidence = None
        if name in receipts:
            if predictor.metadata["selected_epoch"] != receipts[name]["best"]["epoch"]:
                raise ValueError(f"Selected checkpoint mismatch for {name}")
            validation, master_rows = evaluate(predictor.scoring_model, cached, predictor.spec, device,
                                               predictor.classes, 128, keep_predictions=True)
            metrics_path = output / f"{name}-master-validation-metrics.json"
            predictions_path = output / f"{name}-master-validation-predictions.csv"
            atomic_json(metrics_path, validation)
            write_csv(predictions_path, master_rows)
            validation_evidence = {"metrics_sha256": sha256(metrics_path), "predictions_sha256": sha256(predictions_path)}
            recorded = {k: validation[k] for k in ("accuracy", "macro_f1", "loss", "correct", "sample_count")}
            recorded["rice_metrics"] = [m for m in validation["per_class"] if m["class_name"].startswith("rice__")]
        fields, predicted = field_score(predictor, rows)
        exact_counts[name] = Counter(r["class_name"] for r in predicted if r["correct"])
        csv_path = output / f"{name}-field-predictions.csv"
        write_csv(csv_path, predicted)
        results[name] = {"checkpoint_sha256": sha256(predictor.path), "epoch": predictor.metadata["selected_epoch"],
                         "resolution": predictor.spec["input_size"], "validation": recorded, "fields": fields,
                         "mean_field_macro_f1": float(np.mean([v["macro_f1"] for v in fields.values()])),
                         "prediction_file_sha256": sha256(csv_path), "master_validation_evidence": validation_evidence,
                         "run_state": receipts.get(name)}
        print(name, "field correct", {k: (v["correct"], v["support"]) for k, v in fields.items()},
              "master F1", recorded and recorded["macro_f1"], flush=True)

    control, candidate = (results[name] for name in arm_paths)
    gains = {key: candidate["validation"][key] - control["validation"][key] for key in ("macro_f1", "accuracy")}
    gains["mean_field"] = candidate["mean_field_macro_f1"] - control["mean_field_macro_f1"]
    gains["mean_field_vs_deployed"] = candidate["mean_field_macro_f1"] - results["deployed"]["mean_field_macro_f1"]
    gains["per_source"] = {key: value["macro_f1"] - control["fields"][key]["macro_f1"]
                           for key, value in candidate["fields"].items()}
    guards = plan["advance"]
    advance = (
        gains["macro_f1"] >= guards["min_master_macro_f1_delta"]
        and gains["accuracy"] >= guards["min_master_accuracy_delta"]
        and gains["mean_field"] >= guards["min_mean_field_gain"]
        and gains["mean_field_vs_deployed"] >= guards["min_gain_vs_deployed"]
        and min(gains["per_source"].values()) >= guards["min_per_source_gain"]
    )
    target_gains = {label: exact_counts[candidate_name][label] - exact_counts[control_name][label]
                    for label in guards.get("min_target_correct_gain", {})}
    if target_gains:
        gains["target_correct"] = target_gains
        advance = advance and all(delta >= guards["min_target_correct_gain"][label]
                                  for label, delta in target_gains.items())
    atomic_json(target, {"recorded_utc": utc_now(), "device": str(device), "plan_sha256": sha256(plan_path),
                         "master_fingerprint": frozen["fingerprint"], "training": plan["training"],
                         "validation": plan["validation"], "results": results, "deltas": gains,
                         "advance": advance, "course_test_opened": False, "deployment_changed": False})
    print("deltas", gains, "advance", advance, flush=True)


def given_rice(run, output, plan_path=PLAN):
    """Measure condition ranking with the reference crop supplied offline."""
    torch.set_num_threads(4)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "given-rice.json"
    if target.exists():
        raise FileExistsError(target)
    comparison = run / "comparison/result.json"
    original = read(comparison)
    if original["plan_sha256"] != sha256(plan_path):
        raise ValueError("The original comparison uses a different plan")
    plan = read(plan_path)
    _, rows = verify_inputs(plan, release())
    paths = {"deployed": ARTIFACT, **{name: folder / "best_model.pt" for name, folder in study_paths(run, plan).items()}}
    results = {}
    for name, path in paths.items():
        prior = original["results"][name]
        predictor = Predictor(path)
        if sha256(predictor.path) != prior["checkpoint_sha256"]:
            raise ValueError(f"Changed checkpoint for {name}")
        predictor.scoring_model = PredictionScores(predictor.model, POLICY).eval()
        rice_classes = [label for label in predictor.classes if label.startswith("rice__")]
        fields, predicted = field_score(predictor, rows, rice_classes)
        automatic_path = comparison.parent / f"{name}-field-predictions.csv"
        if sha256(automatic_path) != prior["prediction_file_sha256"]:
            raise ValueError(f"Changed automatic prediction file for {name}")
        with automatic_path.open(newline="") as stream:
            original_labels = {row["sha256"]: row["predicted"] for row in csv.DictReader(stream)}
        if {row["sha256"]: row["automatic_label"] for row in predicted} != original_labels:
            raise ValueError(f"Automatic labels changed on CPU for {name}")
        predictions_path = output / f"{name}-given-rice.csv"
        write_csv(predictions_path, predicted)
        for source, scored in fields.items():
            automatic = [row for row in predicted if row["source"] == source]
            replayed = sum(row["automatic_label"] == row["class_name"] for row in automatic)
            wrong_crop = sum(not row["automatic_label"].startswith("rice__") for row in automatic)
            if (replayed, wrong_crop) != (prior["fields"][source]["correct"], prior["fields"][source]["wrong_crop"]):
                raise ValueError(f"Automatic metrics changed on CPU for {name}/{source}")
            scored["recovered_wrong_crop"] = sum(
                row["correct"] and not row["automatic_label"].startswith("rice__") for row in automatic)
        results[name] = {
            "checkpoint_sha256": prior["checkpoint_sha256"], "eligible_classes": rice_classes, "fields": fields,
            "mean_macro_f1": sum(stats["macro_f1"] for stats in fields.values()) / len(fields),
            "predictions_sha256": sha256(predictions_path),
        }
        print(name, {source: (stats["correct"], stats["support"])
                     for source, stats in fields.items()}, flush=True)
    atomic_json(target, {"recorded_utc": utc_now(), "comparison_sha256": sha256(comparison),
                         "validation": original["validation"], "results": results,
                         "device": "cpu", "deployment_changed": False, "course_test_opened": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--given-rice", action="store_true", help="Run the offline supplied-crop diagnostic")
    args = parser.parse_args()
    command = given_rice if args.given_rice else compare
    command(args.run, args.output, args.plan)
