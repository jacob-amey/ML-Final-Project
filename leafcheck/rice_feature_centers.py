"""Probe whether train-only class centers improve the frozen rice feature ranking."""

import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from .common import ROOT, atomic_json, metrics_from_matrix, sha256, utc_now, write_csv
from .data import PixelCache, release
from .evaluate_rice_field_study import ARMS, PLAN, verify_inputs
from .inference import Predictor
from .preprocessing import prepare_batch
from .train import device_for
from .training_addition import PairedTrainingAddition
from .upload_study import ARTIFACT, pixels, read


PROTOCOL = ROOT / "configs/leafcheck_rice_feature_centers_v1.json"
GIVEN_CROP = ROOT / "docs/field_optimization/rice_field_given_crop.json"


@torch.inference_mode()
def extract(predictor, batch, indices, batch_size):
    """Use one feature forward pass per view, including the original head replay."""
    vectors, logits = [], []
    model = predictor.model
    for start in range(0, len(indices), batch_size):
        data, _ = batch(indices[start:start + batch_size])
        x = prepare_batch(data, predictor.spec, predictor.device)
        pooled = []
        log_scores = None
        for view in (x, x.flip(-1)):
            for turns in range(4):
                rotated = torch.rot90(view, turns, (-2, -1)).contiguous(memory_format=torch.channels_last)
                features = model.classifier[0](model.features(rotated)).flatten(1)
                pooled.append(features)
                scores = model.classifier[-1](features).log_softmax(1)
                log_scores = scores if log_scores is None else torch.logaddexp(log_scores, scores)
        vectors.append(torch.stack(pooled).mean(0).cpu())
        logits.append((log_scores - math.log(8)).cpu())
    return torch.cat(vectors), torch.cat(logits)


def metrics(actual, predicted, classes):
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(matrix, (actual, predicted), 1)
    result = metrics_from_matrix(matrix, classes)
    result["per_class"] = [entry for entry in result["per_class"] if entry["support"]]
    result["macro_f1"] = float(np.mean([entry["f1"] for entry in result["per_class"]]))
    result["wrong_crop"] = int(sum(not classes[i].startswith("rice__") for i in predicted))
    result.pop("confusion_matrix")
    return result


def run(output, device):
    output.mkdir(parents=True, exist_ok=True)
    target = output / "result.json"
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(4)
    protocol = read(PROTOCOL)
    if sha256(PLAN) != protocol["rice_study_plan_sha256"] or sha256(GIVEN_CROP) != protocol["given_crop_reference_sha256"]:
        raise ValueError("The registered data plan or reference has changed")
    plan = read(PLAN)
    frozen = release()
    _, field_rows = verify_inputs(plan, frozen)
    predictor = Predictor(ARTIFACT, device)
    side = protocol["input_size"]
    if (sha256(predictor.path) != plan["reference_sha256"] or predictor.classes != frozen["classes"]
            or predictor.spec["input_size"] != side or predictor.policy["name"] != "d4_probability_mean"):
        raise ValueError("The frozen CNN, input size, or inference policy has changed")
    classes = predictor.classes
    rice = np.array([i for i, name in enumerate(classes) if name.startswith("rice__")], dtype=np.int64)
    if len(rice) != 7:
        raise ValueError("Expected seven rice labels")
    training = PixelCache("train", side, frozen)
    validation = PixelCache("val", side, frozen)
    train_idx = np.flatnonzero(np.isin(training.labels, rice))
    val_idx = np.flatnonzero(np.isin(validation.labels, rice))
    batch_size = protocol["batch_size"]
    base, _ = extract(predictor, training.batch, train_idx, batch_size)
    val_vec, val_logits = extract(predictor, validation.batch, val_idx, batch_size)
    print(f"Extracted {len(train_idx)} training and {len(val_idx)} validation rice embeddings", flush=True)

    field = [dict(row, path=ROOT / row["path"]) for row in field_rows]
    field_pixels = pixels(field, side)
    field_labels = np.array([frozen["class_to_idx"][row["class_name"]] for row in field])
    field_data = torch.utils.data.TensorDataset(field_pixels, torch.from_numpy(field_labels))
    field_vec, field_logits = extract(predictor, field_data.__getitem__, np.arange(len(field)), batch_size)
    with torch.inference_mode():
        x = prepare_batch(field_pixels[:batch_size], predictor.spec, predictor.device)
        torch.testing.assert_close(field_logits[:batch_size], predictor.scoring_model(x).cpu(), atol=1e-5, rtol=0)

    mean = base.mean(0)
    base = normalize(base - mean)
    val_vec = normalize(val_vec - mean)
    field_vec = normalize(field_vec - mean)
    val_predictions = {"deployed": rice[val_logits[:, rice].argmax(1).numpy()]}
    field_predictions = {"deployed": rice[field_logits[:, rice].argmax(1).numpy()]}
    extra_targets = {}
    vectors = {}
    for arm in ARMS:
        config = read(ROOT / plan["configs"][arm])
        added = PairedTrainingAddition(training, config["training_addition"], frozen, side, protocol["seed"])
        suffix = np.arange(len(training), len(added))
        vector, _ = extract(predictor, added.batch, suffix, batch_size)
        train_vec = torch.cat((base, normalize(vector - mean)))
        y = np.concatenate((training.labels[train_idx], added.labels[suffix]))
        centers = normalize(torch.stack([train_vec[y == label].mean(0) for label in rice]))
        val_predictions[arm] = rice[(val_vec @ centers.T).argmax(1).numpy()]
        field_predictions[arm] = rice[(field_vec @ centers.T).argmax(1).numpy()]
        extra_targets[arm] = added.labels[suffix].tolist()
        vectors[arm] = centers.tolist()
    if extra_targets["matched_repeat"] != extra_targets["new_field"]:
        raise ValueError("Arm label exposure differs")

    original = read(GIVEN_CROP)["results"]["deployed"]["fields"]
    automatic = field_logits.argmax(1).numpy()
    known_rice = np.isin(automatic, rice)
    source_indexes = {s: np.array([i for i, row in enumerate(field) if row["source"] == s]) for s in original}
    reports = {}
    for arm, prediction in field_predictions.items():
        per_source = {s: metrics(field_labels[idx], prediction[idx], classes) for s, idx in source_indexes.items()}
        routed = np.where(known_rice, prediction, automatic)
        reports[arm] = {
            "master_rice_with_crop": metrics(validation.labels[val_idx], val_predictions[arm], classes),
            "field_with_crop": per_source,
            "mean_field_macro_f1": float(np.mean([m["macro_f1"] for m in per_source.values()])),
            "field_with_original_crop_routing": {s: metrics(field_labels[idx], routed[idx], classes)
                                                  for s, idx in source_indexes.items()},
        }
    for s, expected in original.items():
        replay = reports["deployed"]["field_with_crop"][s]
        if replay["correct"] != expected["correct"] or not math.isclose(replay["macro_f1"], expected["macro_f1"]):
            raise ValueError(f"Frozen given-crop replay differs for {s}")

    candidate = reports["new_field"]
    controls = [reports[name] for name in ("deployed", "matched_repeat")]
    recall = {
        label: float(np.mean(field_predictions["new_field"][field_labels == i] == i))
        for label, i in frozen["class_to_idx"].items() if label in {"rice__healthy", "rice__brown_spot"}
    }
    guards = {
        "mean_field": all(candidate["mean_field_macro_f1"] - control["mean_field_macro_f1"]
                          >= protocol["minimum_mean_field_gain_against_both"] for control in controls),
        "each_source": all(candidate["field_with_crop"][s]["macro_f1"] - control["field_with_crop"][s]["macro_f1"]
                           >= -protocol["maximum_per_source_regression_against_both"] for control in controls for s in original),
        "master_rice": all(candidate["master_rice_with_crop"]["macro_f1"] - control["master_rice_with_crop"]["macro_f1"]
                           >= -protocol["maximum_master_rice_macro_f1_regression_against_both"] for control in controls),
        "healthy_and_brown_spot": min(recall.values()) >= protocol["minimum_healthy_and_brown_spot_recall"],
    }
    prediction_path = output / "field-predictions.csv"
    write_csv(prediction_path, [{**row, "path": str(row["path"].relative_to(ROOT)), "automatic": classes[automatic[i]],
                                **{arm: classes[labels[i]] for arm, labels in field_predictions.items()}}
                               for i, row in enumerate(field)])
    center_path = output / "centers.json"
    atomic_json(center_path, {"rice_classes": [classes[i] for i in rice], "train_mean": mean.tolist(), "centers": vectors})
    atomic_json(target, {
        "recorded_utc": utc_now(), "protocol_sha256": sha256(PROTOCOL), "device": str(device),
        "master_fingerprint": frozen["fingerprint"], "checkpoint_sha256": sha256(predictor.path),
        "training_manifest": plan["training"], "validation_manifest": plan["validation"],
        "training_master_counts": Counter(classes[i] for i in training.labels[train_idx]),
        "training_suffix_counts": Counter(classes[i] for i in extra_targets["new_field"]),
        "validation_rice_count": len(val_idx), "results": reports, "candidate_recall": recall,
        "advance": all(guards.values()), "guards": guards, "center_sha256": sha256(center_path),
        "field_prediction_sha256": sha256(prediction_path), "deployment_changed": False, "course_test_opened": False,
    })
    print({name: row["mean_field_macro_f1"] for name, row in reports.items()}, guards, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "auto"), default="auto")
    args = parser.parse_args()
    run(args.output, device_for(args.device))
