"""Replay the frozen classifier on source-held wheat stripe-rust scenes."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from .common import ROOT, atomic_json, sha256, utc_now, write_csv
from .inference import Predictor
from .upload_study import ARTIFACT, read


REGISTER = ROOT / "data/manifests/leafcheck_nwrd_wheat_diagnostic_v1.json"
SOURCE = ROOT / "data/manifests/leafcheck_nwrd_wheat_source_v1.json"
RELIABILITY = ROOT / "leafcheck-demo/backend/reliability_policy.json"
TARGET = "wheat__yellow_rust"


def summarize(rows):
    return {"support": len(rows), "target_top1": sum(row["automatic"] == TARGET for row in rows),
            "target_top3": sum(row["rank"] <= 3 for row in rows),
            "correct_crop": sum(row["automatic"].startswith("wheat__") for row in rows),
            "target_given_wheat": sum(row["given_wheat"] == TARGET for row in rows),
            "suggestions": sum(row["decision"] == "suggestion" for row in rows),
            "target_suggestions": sum(row["decision"] == "suggestion" and row["automatic"] == TARGET for row in rows),
            "predicted_labels": Counter(row["automatic"] for row in rows)}


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    result = output / "result.json"
    if result.exists():
        raise FileExistsError(result)
    torch.set_num_threads(4)
    predictor = Predictor(ARTIFACT)
    manifest = read(REGISTER)
    policy = read(RELIABILITY)
    if (manifest["source_pin_sha256"] != sha256(SOURCE) or manifest["test_members_used"] != 0
            or manifest["base_fingerprint"] != predictor.metadata["dataset_fingerprint"]
            or policy["screen"] != "max_softmax" or policy["inference_policy"] != predictor.policy["name"]
            or policy["checkpoint_sha256"] != sha256(predictor.path)
            or policy["class_map_sha256"] != sha256(ARTIFACT / "class_to_idx.json")
            or policy["preprocessing_sha256"] != sha256(ARTIFACT / "preprocessing.json")):
        raise ValueError("The source or deployed inference contract changed")
    cases = manifest["records"]
    if (len(cases) != len({row["sha256"] for row in cases}) or len(cases) != sum(manifest["capture_days"].values())
            or any(not row["member"].startswith("train/images/") or row["class_name"] != TARGET
                   or not row["mask_pixels"] for row in cases)):
        raise ValueError("Invalid source-specific development membership")
    predictions = []
    for row in cases:
        source = ROOT / row["path"]
        if sha256(source) != row["sha256"]:
            raise ValueError(f"Changed original {row['member']}")
        result_row = predictor.predict(source)
        scores = result_row["class_scores"]
        ordered = sorted(scores, key=scores.__getitem__, reverse=True)
        guess = result_row["label"]
        if guess != ordered[0]:
            raise ValueError("Top label disagrees with the ordered scores")
        predictions.append({**row, "automatic": guess, "score": scores[guess], "stripe_rust_score": scores[TARGET],
                            "rank": ordered.index(TARGET) + 1,
                            "given_wheat": next(label for label in ordered if label.startswith("wheat__")),
                            "decision": "suggestion" if scores[guess] >= policy["threshold"] else "uncertain"})
    rows_path = output / "predictions.csv"
    write_csv(rows_path, predictions)
    metrics = summarize(predictions)
    atomic_json(result, {"recorded_utc": utc_now(), "manifest_sha256": sha256(REGISTER),
                         "checkpoint_sha256": policy["checkpoint_sha256"], "reliability_sha256": sha256(RELIABILITY),
                         "predictions_sha256": sha256(rows_path), "target": TARGET, "eligible_outputs": len(predictor.classes),
                         "total": metrics, "by_day": {group: summarize([r for r in predictions if r["group"] == group])
                                                       for group in manifest["capture_days"]},
                         "scope": "Descriptive retrieval of the positive stripe-rust annotation. The data have no healthy negatives, no verified plant IDs and may contain other symptoms.",
                         "deployment_changed": False, "course_test_opened": False, "source_test_opened": False})
    print(metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
