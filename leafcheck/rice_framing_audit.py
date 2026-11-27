"""Describe border and framing differences without fitting or rerunning inference."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageOps

from .common import DATA, ROOT, atomic_json, sha256, utc_now, write_csv
from .data import split_rows
from .upload_study import ARTIFACT, read


MASTER = ROOT / "runs/final177/inference_comparison/residual177_224_seed434-d4_probability_mean-predictions.csv"
EVIDENCE = ROOT / "docs/field_optimization"
FIELD = EVIDENCE / "rice_field_deployed_reference.csv"
PADDY = ROOT / "data/raw/leafcheck_field_v14/rice/paddy-doctor-preflight"
TARGETS = {"rice__healthy", "rice__brown_spot"}


def csv_records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def source_rows():
    freeze = read(ARTIFACT / "freeze.json")
    previous = read(EVIDENCE / "rice_field_deployed_reference.json")
    master_context = read(EVIDENCE / "master_wheat_validation_context.json")
    field_members = ROOT / "data/manifests/leafcheck_rice_field_validation_v1.json"
    if (previous["checkpoint_sha256"] != freeze["checkpoint_sha256"] or previous["predictions_sha256"] != sha256(FIELD)
            or previous["validation_manifest_sha256"] != sha256(field_members)
            or master_context["predictions_sha256"] != sha256(MASTER)):
        raise ValueError("Previous frozen scoring evidence changed")
    master_rows = [row for row in split_rows("val") if row["class_name"] in TARGETS]
    saved = {row["image_id"]: row for row in csv_records(MASTER) if row["actual_class"] in TARGETS}
    if len(master_rows) != len(saved):
        raise ValueError("The master rows and saved predictions disagree")
    for row in master_rows:
        scored = saved[row["image_id"]]
        if scored["image_path"] != row["output_relative_path"] or scored["actual_class"] != row["class_name"]:
            raise ValueError(f"Incorrect saved class or path for {row['image_id']}")
        yield ("master_validation", row["class_name"], row["group_id"], DATA / row["output_relative_path"],
               row["sha256"], scored["predicted_class"])
    known = {row["sha256"]: row for row in read(field_members)["records"] if row["class_name"] in TARGETS}
    field = [row for row in csv_records(FIELD) if row["class_name"] in TARGETS]
    if len(field) != len(known) or len({row["sha256"] for row in field}) != len(known):
        raise ValueError("Field prediction membership changed")
    for row in field:
        original = known[row["sha256"]]
        if any(row[key] != original[key] for key in ("class_name", "path", "source", "group")):
            raise ValueError("Changed field prediction labels")
        yield row["source"], row["class_name"], row["group"], ROOT / row["path"], row["sha256"], row["predicted"]
    preview = read(PADDY / "preflight.json")
    if preview["model_inference_run"] or len(preview["records"]) != 48:
        raise ValueError("Expected the unscored Paddy Doctor preview")
    for row in preview["records"]:
        yield "paddy_preview", row["class_name"], row["ordinal_bin"], PADDY / row["file"], row["sha256"], ""


def describe(row):
    source, label, group, path, digest, prediction = row
    if sha256(path) != digest:
        raise ValueError(f"Changed image bytes: {path}")
    with Image.open(path) as original:
        resized = ImageOps.exif_transpose(original).convert("RGB")
        resized.thumbnail((256, 256))
        pixels = np.asarray(resized, dtype=np.int16)
    perimeter = np.concatenate((pixels[0], pixels[-1], pixels[1:-1, 0], pixels[1:-1, -1]))
    center = np.median(perimeter, axis=0)
    flat = np.mean(np.max(np.abs(perimeter - center), axis=1) <= 12)
    white = np.mean((perimeter.min(axis=1) >= 245) & (np.ptp(perimeter, axis=1) <= 12))
    black = np.mean((perimeter.max(axis=1) <= 15) & (np.ptp(perimeter, axis=1) <= 12))
    return {"source": source, "label": label, "capture_group": group, "path": str(path.relative_to(ROOT)),
            "sha256": digest, "predicted": prediction, "perimeter_near_median": float(flat),
            "perimeter_white": float(white), "perimeter_black": float(black)}


def summarize(rows):
    predictions = [r for r in rows if r["predicted"]]
    return {"support": len(rows), "known_or_proxy_groups": len({r["capture_group"] for r in rows}),
            "near_uniform_perimeter": sum(r["perimeter_near_median"] >= 0.85 for r in rows),
            "mostly_white_perimeter": sum(r["perimeter_white"] >= 0.50 for r in rows),
            "mostly_black_perimeter": sum(r["perimeter_black"] >= 0.50 for r in rows),
            "median_perimeter_near_median": median(r["perimeter_near_median"] for r in rows),
            "scored": len(predictions), "correct": sum(r["predicted"] == r["label"] for r in predictions),
            "wrong_crop": sum(not r["predicted"].startswith("rice__") for r in predictions)}


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists():
        raise FileExistsError(output / "result.json")
    with ThreadPoolExecutor(4) as workers:
        described = list(workers.map(describe, source_rows()))
    grouped = defaultdict(list)
    for row in described:
        grouped[row["source"], row["label"]].append(row)
    path = output / "rows.csv"
    write_csv(path, described)
    result = {"recorded_utc": utc_now(), "rows_sha256": sha256(path),
              "method": "EXIF-corrected RGB thumbnail with long side up to 256. Near-uniform requires 85% of perimeter pixels within 12 RGB levels of each channel median. White and black require 50% of perimeter pixels at or above 245 or at or below 15 in every channel with channel spread ≤12.",
              "scope": "Image appearance and existing prediction counts only. A border is a framing proxy rather than a verified background or a causal signal. Rows may share specimens.",
              "by_source_and_label": {f"{source}/{label}": summarize(rows) for (source, label), rows in grouped.items()},
              "master_predictions_sha256": sha256(MASTER), "field_predictions_sha256": sha256(FIELD),
              "new_model_inference": False, "holdouts_used": False}
    atomic_json(output / "result.json", result)
    print(result["by_source_and_label"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
