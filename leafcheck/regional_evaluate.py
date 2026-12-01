"""Freeze a regional winner, evaluate it once, and produce local model artifacts."""

import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from .common import atomic_json, better, metrics_from_matrix, sha256, utc_now, write_csv
from .data import PixelCache, build_cache
from .inference import Predictor
from .preprocessing import image_tensor
from .regional_data import directory, release
from .scoring import PredictionScores
from .train import device_for, evaluate

MIN_D4_GAIN = .002
CPU_P95_LIMIT_MS = 500


def read(path):
    return json.loads(path.read_text())


def summary(metrics, predictions):
    classes = metrics["per_class"]
    confidence = np.array([row["score"] for row in predictions])
    correct = np.array([row["correct"] for row in predictions], dtype=np.float64)
    bins = np.minimum((confidence * 15).astype(int), 14)
    reliability = []
    for b in range(15):
        selected = bins == b
        if selected.any():
            reliability.append({"bin": b, "count": int(selected.sum()), "accuracy": correct[selected].mean().item(),
                                "mean_score": confidence[selected].mean().item()})
    ece = sum(row["count"] * abs(row["accuracy"] - row["mean_score"]) for row in reliability) / len(predictions)
    wrong_crop = sum(row["actual_class"].split("__", 1)[0] != row["predicted_class"].split("__", 1)[0]
                     for row in predictions)
    matrix = np.asarray(metrics["confusion_matrix"])
    errors = [(int(matrix[i, j]), a["class_name"], b["class_name"])
              for i, a in enumerate(classes) for j, b in enumerate(classes) if i != j and matrix[i, j]]
    errors.sort(reverse=True)
    directions = {}
    for crop in ("tomato", "potato"):
        for first, second in (("early", "late"), ("late", "early")):
            matching = [row for row in predictions if row["actual_class"] == f"{crop}__{first}_blight"]
            directions[f"{crop}_{first}_to_{second}"] = {
                "confusions": sum(row["predicted_class"] == f"{crop}__{second}_blight" for row in matching),
                "support": len(matching),
                "wrong_crop": sum(row["predicted_class"].split("__", 1)[0] != crop for row in matching),
            }
    return {
        **metrics, "macro_precision": sum(row["precision"] for row in classes) / len(classes),
        "macro_recall": sum(row["recall"] for row in classes) / len(classes),
        "balanced_accuracy": sum(row["recall"] for row in classes if row["support"]) / sum(bool(row["support"]) for row in classes),
        "weighted_f1": sum(row["f1"] * row["support"] for row in classes) / len(predictions),
        "ece_15_bins": ece, "calibration_bins": reliability, "wrong_crop_count": wrong_crop,
        "confident_errors_at_0_90": int(((correct == 0) & (confidence >= .90)).sum()),
        "blight_errors": directions, "top_confusions": [
            {"count": count, "actual": actual, "predicted": predicted}
            for count, actual, predicted in errors[:25]],
    }


def scored(predictor, name, cached, frozen, batch_size):
    scorer = PredictionScores(predictor.model, {"name": name}).eval()
    metrics, rows = evaluate(scorer, cached, predictor.spec, predictor.device, frozen["classes"], batch_size, True)
    return summary(metrics, rows), rows


def latency(predictor, image):
    tensor = image_tensor(image, predictor.spec, "cpu")
    findings = {}
    for name in ("single_view", "d4_probability_mean"):
        scorer = PredictionScores(predictor.model, {"name": name}).eval()
        with torch.inference_mode():
            for _ in range(3):
                scorer(tensor)
            values = []
            for _ in range(20):
                began = time.perf_counter()
                scorer(tensor)
                values.append((time.perf_counter() - began) * 1000)
        findings[name] = {"median_ms": float(np.median(values)), "p95_ms": float(np.percentile(values, 95))}
    return {"device": "CPU", "torch_threads": torch.get_num_threads(),
            "scope": "warm batch-one forward pass, cached input tensor", "samples_per_policy": 20, "policies": findings}


def frequency_rule(training, evaluation, classes):
    majority = int(np.bincount(training.labels, minlength=len(classes)).argmax())
    matrix = np.zeros((len(classes), len(classes)), np.int64)
    matrix[:, majority] = np.bincount(evaluation.labels, minlength=len(classes))
    return {**metrics_from_matrix(matrix, classes), "predicted_class": classes[majority]}


def compare_policies(root, frozen, run):
    checkpoint_path = run / "best_model.pt"
    dev = device_for("auto")
    predictor = Predictor(checkpoint_path, device=str(dev))
    if predictor.metadata["dataset_fingerprint"] != frozen["fingerprint"]:
        raise ValueError("Selected checkpoint is from a different release")
    config = read(run / "config.json")
    cache_dir = directory(root / "cache", frozen, config["input_size"])
    val = PixelCache("val", config["input_size"], frozen, directory=cache_dir)
    results, predictions = {}, {}
    for policy in ("single_view", "d4_probability_mean"):
        results[policy], predictions[policy] = scored(predictor, policy, val, frozen, config["validation_batch_size"])
    single = results["single_view"]
    assert abs(single["macro_f1"] - predictor.metadata["validation"]["macro_f1"]) < 1e-12
    assert single["correct"] == predictor.metadata["validation"]["correct"]
    cpu_predictor = Predictor(checkpoint_path)
    benchmark_file = Path(frozen["root"]) / val.rows[0]["output_relative_path"]
    timing = latency(cpu_predictor, benchmark_file)
    gain = results["d4_probability_mean"]["macro_f1"] - single["macro_f1"]
    policy = "d4_probability_mean" if gain >= MIN_D4_GAIN and timing["policies"]["d4_probability_mean"]["p95_ms"] <= CPU_P95_LIMIT_MS else "single_view"
    return {"policies": results, "macro_f1_gain": gain, "selected": policy,
            "minimum_gain": MIN_D4_GAIN, "cpu_p95_limit_ms": CPU_P95_LIMIT_MS, "latency": timing}, predictions[policy]


def freeze_study(root, frozen, nominated):
    artifact = root / "final"
    if nominated is None:
        raise FileNotFoundError("The regional freeze does not exist")
    candidates = [run for run in (root / "experiments").iterdir()
                  if run.name in {"v2-baseline", "v2-targeted"}
                  and (run / "status.json").exists() and read(run / "status.json")["state"] == "complete"]
    if nominated not in candidates:
        raise ValueError("Selection requires a completed training run")
    artifact.mkdir(exist_ok=True)
    summaries = {}
    winner, winner_metrics, selected_predictions = None, None, None
    for run in sorted(candidates):
        results, predictions = compare_policies(root, frozen, run)
        summaries[run.name] = results
        metrics = results["policies"][results["selected"]]
        if better(metrics, winner_metrics):
            winner, winner_metrics, selected_predictions = run, metrics, predictions
    selected = summaries[winner.name]
    policy = selected["selected"]
    print(f"Validation selected {winner.name} with {policy} at macro F1 {winner_metrics['macro_f1']:.6f}", flush=True)
    atomic_json(artifact / "validation_policy_comparison.json", {
        **selected, "initial_single_view_nomination": nominated.name, "candidate_policies": summaries,
    })
    write_csv(artifact / "validation_predictions.csv", selected_predictions)
    atomic_json(artifact / "validation_metrics.json", winner_metrics)
    for item in ("class_to_idx.json", "preprocessing.json", "config.json", "environment.json", "history.csv"):
        shutil.copy2(winner / item, artifact / item)
    for source, dest in (("best_model.pt", "model.pt"), ("last.pt", "last.pt")):
        temporary = artifact / f".{dest}.copy"
        shutil.copy2(winner / source, temporary)
        temporary.replace(artifact / dest)
    size = read(artifact / "config.json")["input_size"]
    cache_dir = directory(root / "cache", frozen, size)
    training = PixelCache("train", size, frozen, directory=cache_dir)
    validation = PixelCache("val", size, frozen, directory=cache_dir)
    atomic_json(artifact / "validation_baseline_metrics.json", frequency_rule(training, validation, frozen["classes"]))
    payload = {
        "model_version": "leafcheck125-regional-v1", "run": winner.name, "frozen_utc": utc_now(),
        "dataset_fingerprint": frozen["fingerprint"], "checkpoint_sha256": sha256(artifact / "model.pt"),
        "resume_sha256": sha256(artifact / "last.pt"), "class_map_sha256": sha256(artifact / "class_to_idx.json"),
        "preprocessing_sha256": sha256(artifact / "preprocessing.json"), "inference_policy": {"name": policy},
        "deployment_validation": {key: winner_metrics[key] for key in ("accuracy", "macro_f1", "loss", "sample_count", "correct")},
        "selection_threshold": None, "calibration": None,
    }
    atomic_json(artifact / "freeze.json", payload)
    return payload


def finalize(root, frozen, winner=None):
    from .regional_report import report

    torch.set_num_threads(4)
    artifact = root / "final"
    freeze = read(artifact / "freeze.json") if (artifact / "freeze.json").exists() else freeze_study(root, frozen, winner)
    files = {"model.pt": "checkpoint_sha256", "last.pt": "resume_sha256", "class_to_idx.json": "class_map_sha256",
             "preprocessing.json": "preprocessing_sha256"}
    if freeze["dataset_fingerprint"] != frozen["fingerprint"] or any(
        sha256(artifact / name) != freeze[key] for name, key in files.items()
    ):
        raise ValueError("Frozen regional artifact or dataset identity changed")
    atomic_json(artifact / "artifact.json", freeze)
    predictor = Predictor(artifact, device=str(device_for("auto")))
    size = predictor.spec["input_size"]
    cache_dir = directory(root / "cache", frozen, size)
    receipt = artifact / "test_receipt.json"
    if not receipt.exists():
        # Development only inspected test membership and headers.
        build_cache("test", size, frozen, directory=cache_dir)
        test = PixelCache("test", size, frozen, allow_test=True, directory=cache_dir)
        metrics, predictions = scored(predictor, freeze["inference_policy"]["name"], test, frozen,
                                      read(artifact / "config.json")["validation_batch_size"])
        assert metrics["sample_count"] == frozen["split_counts"]["test"]
        assert len({row["image_id"] for row in predictions}) == frozen["split_counts"]["test"]
        atomic_json(artifact / "test_metrics.json", metrics)
        write_csv(artifact / "test_predictions.csv", predictions)
        training = PixelCache("train", size, frozen, directory=cache_dir)
        atomic_json(artifact / "baseline_metrics.json", frequency_rule(training, test, frozen["classes"]))
        outputs = ("test_metrics.json", "test_predictions.csv", "baseline_metrics.json")
        atomic_json(receipt, {"checkpoint_sha256": freeze["checkpoint_sha256"], "policy": freeze["inference_policy"],
                              "dataset_fingerprint": frozen["fingerprint"], "evaluated_utc": utc_now(),
                              "files_sha256": {name: sha256(artifact / name) for name in outputs}})
    evidence = read(receipt)
    if evidence["checkpoint_sha256"] != freeze["checkpoint_sha256"] or evidence["dataset_fingerprint"] != frozen["fingerprint"] or evidence["policy"] != freeze["inference_policy"] or any(
        sha256(artifact / name) != digest for name, digest in evidence["files_sha256"].items()
    ):
        raise ValueError("Frozen evaluation receipt does not match its artifact")
    dataset = Path(frozen["root"])
    validation = PixelCache("val", size, frozen, directory=cache_dir)
    sample = dataset / validation.rows[0]["output_relative_path"]
    cpu = Predictor(artifact)
    prediction = cpu.predict(sample)
    assert len(prediction["class_scores"]) == 125 and abs(sum(prediction["class_scores"].values()) - 1.) < 1e-5
    actual_cache, _ = validation.batch(np.array([0]))
    from .preprocessing import prepare_batch
    with torch.inference_mode():
        expected = cpu.scoring_model(prepare_batch(actual_cache, cpu.spec, "cpu")).softmax(1)[0].numpy()
    np.testing.assert_allclose(list(prediction["class_scores"].values()), expected, atol=1e-6, rtol=0)
    atomic_json(artifact / "inference_verification.json", {"input_file": str(sample), "cached_path_parity": True,
                "checkpoint_sha256": freeze["checkpoint_sha256"], "model_bytes": (artifact / "model.pt").stat().st_size,
                "prediction": prediction})
    report(root, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    finalize(args.study.resolve(), release(args.dataset))
