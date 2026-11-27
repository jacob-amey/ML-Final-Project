"""Independently reconcile a rice comparison with its registered development files."""

import argparse
from collections import Counter
import csv
import json
from math import ceil, isclose
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leafcheck.common import sha256
from leafcheck.data import split_rows


def load(path):
    return json.loads(path.read_text())


def keyed_csv(path, key, digest):
    if sha256(path) != digest:
        raise ValueError(f"Prediction hash differs at {path}")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keyed = {r[key]: r for r in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"Duplicate {key} in {path}")
    return keyed


def recompute(pairs, labels):
    support = Counter(a for a, _ in pairs)
    counts = Counter(p for _, p in pairs)
    correct = Counter(a for a, p in pairs if a == p)
    macro = mean(2 * correct[c] / (support[c] + counts[c]) if support[c] + counts[c] else 0 for c in labels)
    return support, correct, macro


def verify_field(rows, roster, results, labels, automatic=None):
    if rows.keys() != roster.keys():
        raise ValueError("Field predictions differ from the declared roster")
    for key, row in rows.items():
        for column in ("class_name", "source", "group"):
            if row[column] != roster[key][column]:
                raise ValueError(f"Field {column} differs for {key}")
        if row["predicted"] not in labels or (automatic is not None and row["automatic_label"] != automatic[key]["predicted"]):
            raise ValueError(f"Prediction is outside the exact scoring contract for {key}")
    if set(results) != {row["source"] for row in rows.values()}:
        raise ValueError("Changed field sources")
    totals = Counter()
    for source, recorded in results.items():
        subset = [row for row in rows.values() if row["source"] == source]
        pairs = [(row["class_name"], row["predicted"]) for row in subset]
        support, correct, macro = recompute(pairs, {a for a, _ in pairs})
        observed = {row["class_name"]: row["support"] for row in recorded["represented_classes"]}
        recovered = sum(row["class_name"] == row["predicted"] and not row.get("automatic_label", "rice__").startswith("rice__")
                        for row in subset)
        wrong_crops = sum(not guess.startswith("rice__") for _, guess in pairs)
        if (support != observed or sum(correct.values()) != recorded["correct"]
                or len(subset) != recorded["support"] or not isclose(macro, recorded["macro_f1"], abs_tol=1e-12)
                or wrong_crops != recorded["wrong_crop"] or recovered != recorded.get("recovered_wrong_crop", 0)):
            raise ValueError(f"Field metrics disagree for {source}")
        totals.update(correct)
    return totals


def verify(run, plan_path):
    plan = load(plan_path)
    comparison = run / "comparison/result.json"
    result = load(comparison)
    if result["plan_sha256"] != sha256(plan_path) or result["course_test_opened"] or result["deployment_changed"]:
        raise ValueError("Changed plan or evaluation boundary")
    validation_path = ROOT / plan["validation"]["path"]
    if sha256(validation_path) != plan["validation"]["sha256"]:
        raise ValueError("Changed field validation manifest")
    validation_rows = load(validation_path)["records"]
    roster = {row["sha256"]: row for row in validation_rows}
    mapping = load(ROOT / "artifacts/leafcheck177-v1/class_to_idx.json")
    labels = set(mapping)
    rice_order = [label for label in sorted(mapping, key=mapping.__getitem__) if label.startswith("rice__")]
    master = {row["image_id"]: row["class_name"] for row in split_rows("val")}
    if (len(validation_rows), len(roster), len(labels), len(master)) != (257, 257, 177, 16836):
        raise ValueError("Different study coverage")
    conditional_path = run / "known-crop/given-rice.json"
    conditional = load(conditional_path) if conditional_path.exists() else None
    if conditional and (conditional["comparison_sha256"] != sha256(comparison)
                        or conditional["course_test_opened"] or conditional["deployment_changed"]):
        raise ValueError("Supplied-crop evaluation refers to a different comparison")
    counts, restricted = {}, {}
    for name, recorded in result["results"].items():
        folder = comparison.parent
        rows = keyed_csv(folder / f"{name}-field-predictions.csv", "sha256", recorded["prediction_file_sha256"])
        counts[name] = verify_field(rows, roster, recorded["fields"], labels)
        if conditional:
            item = conditional["results"][name]
            if (item["eligible_classes"] != rice_order
                    or item["checkpoint_sha256"] != recorded["checkpoint_sha256"]):
                raise ValueError("Supplied-crop checkpoint or class order differs")
            filtered = keyed_csv(conditional_path.parent / f"{name}-given-rice.csv", "sha256", item["predictions_sha256"])
            restricted[name] = verify_field(filtered, roster, item["fields"], item["eligible_classes"], rows)
        if name == "deployed":
            checkpoint = ROOT / "artifacts/leafcheck177-v1/model.pt"
        else:
            checkpoint = run / name / "best_model.pt"
            if name == "paddy_only":
                checkpoint = ROOT / plan["completed_control"]["run"] / "new_field/best_model.pt"
            state = load(checkpoint.parent / "status.json")
            config = load(ROOT / plan["configs"][name])
            training = load(ROOT / config["training_addition"]["manifest"])
            steps = plan["epochs"] * ceil((59008 + len(training["members"])) / config["batch_size"])
            if (state["state"] != "complete" or state["completed_epochs"] != plan["epochs"]
                    or not state["checkpoint_reload_verified"] or state["total_steps"] != steps
                    or state["best"]["epoch"] != recorded["epoch"]):
                raise ValueError(f"Incomplete or mismatched run for {name}")
            saved = recorded["master_validation_evidence"]
            metrics_path = folder / f"{name}-master-validation-metrics.json"
            if sha256(metrics_path) != saved["metrics_sha256"]:
                raise ValueError(f"Master metric hash differs for {name}")
            predictions = keyed_csv(folder / f"{name}-master-validation-predictions.csv", "image_id", saved["predictions_sha256"])
            if {key: row["actual_class"] for key, row in predictions.items()} != master:
                raise ValueError(f"Master membership differs for {name}")
            pairs = [(row["actual_class"], row["predicted_class"]) for row in predictions.values()]
            support, correct, macro = recompute(pairs, labels)
            metrics = recorded["validation"]
            if (not all(guess in labels for _, guess in pairs)
                    or support != {r["class_name"]: r["support"] for r in load(metrics_path)["per_class"]}
                    or sum(correct.values()) != metrics["correct"]
                    or not isclose(macro, metrics["macro_f1"], abs_tol=1e-12)
                    or not isclose(sum(correct.values()) / len(master), metrics["accuracy"], abs_tol=1e-12)):
                raise ValueError(f"Master metrics disagree for {name}")
        if (sha256(checkpoint) != recorded["checkpoint_sha256"]
                or (name == "deployed" and recorded["checkpoint_sha256"] != plan["reference_sha256"])):
            raise ValueError(f"Checkpoint differs for {name}")

    control = "paddy_only" if "completed_control" in plan else "matched_repeat"
    guards, gains = plan["advance"], result["deltas"]
    prior, after = (result["results"][arm] for arm in (control, "new_field"))
    field_mean = {}
    for name, record in result["results"].items():
        field_mean[name] = mean(item["macro_f1"] for item in record["fields"].values())
        if not isclose(record["mean_field_macro_f1"], field_mean[name], abs_tol=1e-12):
            raise ValueError(f"Different mean field macro-F1 for {name}")
    expected_gains = {stat: after["validation"][stat] - prior["validation"][stat] for stat in ("macro_f1", "accuracy")}
    expected_gains["mean_field"] = field_mean["new_field"] - field_mean[control]
    expected_gains["mean_field_vs_deployed"] = field_mean["new_field"] - field_mean["deployed"]
    if (any(not isclose(gains[key], value, abs_tol=1e-12) for key, value in expected_gains.items())
            or any(not isclose(gains["per_source"][source], value["macro_f1"] - prior["fields"][source]["macro_f1"],
                               abs_tol=1e-12) for source, value in after["fields"].items())):
        raise ValueError("Different paired gains")
    target_deltas = {label: counts["new_field"][label] - counts[control][label]
                     for label in guards.get("min_target_correct_gain", {})}
    expected = (gains["macro_f1"] >= guards["min_master_macro_f1_delta"]
                and gains["accuracy"] >= guards["min_master_accuracy_delta"]
                and gains["mean_field"] >= guards["min_mean_field_gain"]
                and gains["mean_field_vs_deployed"] >= guards["min_gain_vs_deployed"]
                and min(gains["per_source"].values()) >= guards["min_per_source_gain"]
                and all(n >= guards["min_target_correct_gain"][k] for k, n in target_deltas.items()))
    if gains.get("target_correct", {}) != target_deltas or result["advance"] != expected:
        raise ValueError("Different advancement decision")
    print(json.dumps({"automatic_correct": counts, "supplied_crop_correct": restricted, "advance": expected}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    arguments = parser.parse_args()
    verify(arguments.run, arguments.plan)
