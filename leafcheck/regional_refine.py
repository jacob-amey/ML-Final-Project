"""Compare regional continuations on fixed validation images and group-paired stress tests."""

import argparse
from collections import defaultdict, Counter
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch

from .common import atomic_json, metrics_from_matrix, sha256, update_matrix, write_csv
from .data import PixelCache
from .inference import Predictor
from .preprocessing import prepare_batch
from .regional_data import directory, release
from .train import device_for


def read(path):
    return json.loads(path.read_text())


def keyed(text):
    return hashlib.sha256(text.encode()).hexdigest()


def stress_indices(cache):
    by_class = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(cache.rows):
        by_class[cache.labels[i]][row["group_id"]].append(i)
    sample = []
    for groups in by_class.values():
        sequence = [sorted(members, key=lambda i: keyed(cache.rows[i]["image_id"]))
                    for _, members in sorted(groups.items(), key=lambda pair: keyed(pair[0]))]
        ordered = sorted(((offset, j, index) for j, rows in enumerate(sequence)
                          for offset, index in enumerate(rows)))
        sample.extend(index for _, _, index in ordered[:40])
    return np.array(sorted(sample), dtype=np.int64)


def stress_image(img, variant):
    image = Image.fromarray(img)
    if variant == "dim":
        return np.asarray(image.point([max(0, round(x * .72)) for x in range(256)] * 3))
    if variant == "detail":
        side = image.width
        image = image.resize((side // 2, side // 2), Image.Resampling.BILINEAR)
        image = image.filter(ImageFilter.GaussianBlur(.65)).resize((side, side), Image.Resampling.BILINEAR)
        with io.BytesIO() as stream:
            image.save(stream, "JPEG", quality=43)
            stream.seek(0)
            with Image.open(stream) as decoded:
                return np.array(decoded.convert("RGB"))
    if variant == "framing":
        side = image.width
        reduced = image.resize((round(side * .83), round(side * .83)), Image.Resampling.BILINEAR)
        image = ImageOps.expand(reduced.rotate(8, resample=Image.Resampling.BILINEAR, fillcolor=(128,) * 3),
                                border=(0, 0, side - reduced.width, side - reduced.height), fill=(128,) * 3)
        return np.asarray(image)
    raise ValueError(variant)


@torch.inference_mode()
def score_cache(predictor, cache, indices, variant=None):
    chunks = []
    for start in range(0, len(indices), 256):
        raw, _ = cache.batch(indices[start:start + 256])
        if variant:
            raw = torch.from_numpy(np.stack([stress_image(im, variant) for im in raw.numpy()]))
        x = prepare_batch(raw, predictor.spec, predictor.device)
        chunks.append(predictor.scoring_model(x).cpu().numpy())
    scores = np.concatenate(chunks)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite regional model scores")
    return scores


def probabilities(z, temperature=1.):
    result = z.astype(np.float64) / temperature
    result -= result.max(axis=1, keepdims=True)
    np.exp(result, out=result)
    return result / result.sum(axis=1, keepdims=True)


def confidence_metrics(p, actual):
    predicted = p.argmax(1)
    confidence = p.max(1)
    correct = predicted == actual
    true_score = p[np.arange(len(actual)), actual]
    bins = np.minimum((confidence * 15).astype(int), 14)
    reliability = []
    for index in range(15):
        mask = bins == index
        if mask.any():
            reliability.append({"count": int(mask.sum()), "mean_confidence": confidence[mask].mean().item(),
                                "accuracy": correct[mask].mean().item()})
    return {
        "nll": float(-np.log(true_score).mean()),
        "brier": float((np.square(p).sum(1) + 1 - 2 * true_score).mean()),
        "ece": sum(r["count"] * abs(r["mean_confidence"] - r["accuracy"]) for r in reliability) / len(actual),
        "high_confidence_errors": int((~correct & (confidence >= .90)).sum()), "reliability": reliability,
    }


def summarize(scores, actual, classes, temperature=1.):
    p = probabilities(scores, temperature)
    predicted = p.argmax(1)
    correct = predicted == actual
    crops = np.array([key.split("__", 1)[0] for key in classes])
    same_crop = crops[predicted] == crops[actual]
    healthy = np.array([key.endswith("__healthy") or key.endswith("__fresh_leaf") for key in classes])
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    update_matrix(matrix, actual, predicted)
    confidence = confidence_metrics(p, actual)
    metrics = metrics_from_matrix(matrix, classes, confidence["nll"])
    per = metrics["per_class"]
    rare = [r["f1"] for r in per if 0 < r["support"] < 20]
    top3 = np.argpartition(p, -3, axis=1)[:, -3:]
    return {**metrics, **confidence, "weighted_f1": sum(r["f1"] * r["support"] for r in per) / len(actual),
            "macro_precision": sum(r["precision"] for r in per) / len(per),
            "macro_recall": sum(r["recall"] for r in per) / len(per),
            "balanced_accuracy": sum(r["recall"] for r in per if r["support"]) / sum(bool(r["support"]) for r in per),
            "crop_accuracy": float(same_crop.mean()), "joint_condition_accuracy": float(correct.mean()),
            "condition_accuracy_given_correct_crop": float(correct.sum() / max(1, same_crop.sum())),
            "top3": float((top3 == actual[:, None]).any(1).mean()),
            "wrong_crop": int((~same_crop).sum()), "same_crop_wrong_condition": int((same_crop & ~correct).sum()),
            "healthy_to_disease_same_crop": int((same_crop & healthy[actual] & ~healthy[predicted]).sum()),
            "disease_to_healthy_same_crop": int((same_crop & ~healthy[actual] & healthy[predicted]).sum()),
            "worst_f1": min(r["f1"] for r in per if r["support"]),
            "zero_recall": sum(r["recall"] == 0 for r in per if r["support"]),
            "rare_f1": float(np.mean(rare)) if rare else None,
            }


def load_predictor(parent, path, device):
    predictor = Predictor(path, str(device), load_evaluation=False)
    policy = read(parent / "freeze.json")["inference_policy"]
    from .scoring import PredictionScores
    predictor.scoring_model = PredictionScores(predictor.model, policy).to(device).eval()
    return predictor


def evaluate_one(root, original, cache, frozen, indices, label, checkpoint, device):
    output = root / "scores" / label
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = sha256(checkpoint)
    spec_file = output / "metrics.json"
    if spec_file.exists() and read(spec_file)["checkpoint_sha256"] == fingerprint:
        return read(spec_file)
    p = load_predictor(original, checkpoint, device)
    if p.metadata["dataset_fingerprint"] != frozen["fingerprint"] or p.classes != frozen["classes"]:
        raise ValueError("Candidate does not match the paired validation contract")
    results = {}
    for variant in ("clean", "dim", "detail", "framing"):
        selected = np.arange(len(cache)) if variant == "clean" else indices
        scores = score_cache(p, cache, selected, None if variant == "clean" else variant)
        np.save(output / f"{variant}.npy", scores, allow_pickle=False)
        results[variant] = summarize(scores, cache.labels[selected], p.classes)
    clean_scores = np.load(output / "clean.npy", allow_pickle=False)
    results["matching_clean_stress_subset"] = summarize(clean_scores[indices], cache.labels[indices], p.classes)
    results["stress_mean_macro_f1"] = float(np.mean([results[v]["macro_f1"] for v in ("dim", "detail", "framing")]))
    results["checkpoint_sha256"] = fingerprint
    atomic_json(spec_file, results)
    return results


def macro_weighted(actual, predicted, weights, classes=125):
    tp = np.bincount(actual[actual == predicted], weights[actual == predicted], minlength=classes)
    denominator = np.bincount(actual, weights, minlength=classes) + np.bincount(predicted, weights, minlength=classes)
    return np.divide(2 * tp, denominator, out=np.zeros(classes), where=denominator > 0).mean()


def paired_interval(cache, stress, original_dir, candidate_dir, variants, confidence=.90):
    rng = np.random.default_rng(2347)
    predictions = []
    all_groups = sorted({r["group_id"] for r in cache.rows})
    by_group = {key: i for i, key in enumerate(all_groups)}
    group_indices = np.array([by_group[row["group_id"]] for row in cache.rows])
    for variant in variants:
        rows = np.arange(len(cache)) if variant == "clean" else stress
        actual = cache.labels[rows]
        parent = np.load(original_dir / f"{variant}.npy", allow_pickle=False).argmax(1)
        candidate = np.load(candidate_dir / f"{variant}.npy", allow_pickle=False).argmax(1)
        predictions.append((actual, parent, candidate, group_indices[rows]))
    gains = []
    for _ in range(400):
        weights = np.bincount(rng.integers(0, len(all_groups), len(all_groups)), minlength=len(all_groups))
        gains.append(np.mean([macro_weighted(a, b, weights[g]) - macro_weighted(a, c, weights[g])
                              for a, c, b, g in predictions]))
    tail = 100 * (1 - confidence) / 2
    return np.percentile(gains, [tail, 100 - tail]).tolist()


def calibration(root, cache, selected):
    scores = np.load(root / "scores" / selected / "clean.npy", allow_pickle=False)
    fit = np.array([int(keyed("temperature-v1:" + row["group_id"])[:8], 16) % 3 == 0 for row in cache.rows])
    if not fit.any() or fit.all():
        raise ValueError("Calibration needs disjoint nonempty capture groups")
    fit_scores = scores[fit].astype(np.float64)
    expected = fit_scores[np.arange(fit.sum()), cache.labels[fit]]
    # Cross-entropy is convex in inverse temperature. Bisect its monotone derivative.
    low, high = 1 / 3.0, 1 / .45
    for _ in range(32):
        inverse = (low + high) / 2
        slope = ((probabilities(fit_scores, 1 / inverse) * fit_scores).sum(1) - expected).mean()
        if slope < 0:
            low = inverse
        else:
            high = inverse
    temperature = 2 / (low + high)
    raw = confidence_metrics(probabilities(scores[~fit]), cache.labels[~fit])
    calibrated = confidence_metrics(probabilities(scores[~fit], temperature), cache.labels[~fit])
    accepted = calibrated["nll"] < raw["nll"] - .0001 and calibrated["brier"] < raw["brier"]
    return {"fit_sample_count": int(fit.sum()), "assessment_sample_count": int((~fit).sum()),
            "fit_capture_groups": len({r["group_id"] for r, use in zip(cache.rows, fit) if use}),
            "fitted_temperature": temperature, "deployed_temperature": temperature if accepted else 1.0,
            "raw": raw, "calibrated": calibrated, "adopted": bool(accepted)}


def choose(root, cache, indices, results):
    baseline = results["original"]
    winning = "original"
    report = {}
    for key, result in results.items():
        if key == "original":
            continue
        clean = result["clean"]["macro_f1"] - baseline["clean"]["macro_f1"]
        crop = result["clean"]["crop_accuracy"] - baseline["clean"]["crop_accuracy"]
        stress = result["stress_mean_macro_f1"] - baseline["stress_mean_macro_f1"]
        primary = clean >= .003 and crop >= -.002 and stress >= -.003
        secondary = stress >= .008 and clean >= -.002 and crop >= -.002
        variants = ("clean",) if primary or not secondary else ("dim", "detail", "framing")
        interval = paired_interval(cache, indices, root / "scores/original", root / "scores" / key, variants)
        accepted = (primary or secondary) and interval[0] > 0
        report[key] = {"clean_macro_f1_delta": clean, "crop_accuracy_delta": crop, "stress_macro_f1_delta": stress,
                       "paired_90_percent_interval": interval, "interval_endpoint": "clean" if variants == ("clean",) else "stress",
                       "qualifies": accepted}
        if accepted and (winning == "original" or result["clean"]["macro_f1"] > results[winning]["clean"]["macro_f1"]):
            winning = key
    return {"selected": winning, "candidates": report}


def context(original):
    config = read(original / "config.json")
    data = config["regional_dataset"]
    frozen = release(data["root"])
    cache = PixelCache("val", config["input_size"], frozen,
                       directory=directory(data["cache_root"], frozen, config["input_size"]))
    return frozen, cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    frozen, cache = context(args.original)
    study = args.root
    indices = stress_indices(cache)
    write_csv(study / "stress_membership.csv", [cache.rows[i] for i in indices])
    candidates = {"original": args.original / "model.pt"}
    if not args.baseline_only:
        for run in sorted((study / "experiments").iterdir()):
            status = run / "status.json"
            if status.exists() and read(status)["state"] == "complete":
                candidates[run.name] = run / "best_model.pt"
    results = {}
    for name, path in candidates.items():
        results[name] = evaluate_one(study, args.original, cache, frozen, indices, name, path, device_for(args.device))
        print(name, "clean", results[name]["clean"]["macro_f1"],
              "stress", results[name]["stress_mean_macro_f1"], flush=True)
    if not args.baseline_only:
        decision = choose(study, cache, indices, results)
        decision["calibration"] = calibration(study, cache, decision["selected"])
        atomic_json(study / "decision.json", decision)
        print(decision["selected"], flush=True)


if __name__ == "__main__":
    main()
