"""Measure the effect of expert-localized framing on fixed rice development photos."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from .common import ROOT, atomic_json, sha256, utc_now, write_csv
from .inference import Predictor
from .preprocessing import prepare_batch, prepare_pil
from .rice_field_diagnostic import BLAST_FAMILY, MEMBERSHIP, RAW
from .upload_study import ARTIFACT, read, rows


PLAN = ROOT / "configs/leafcheck_rice_annotated_region_v1.json"
REFERENCE = ROOT / "docs/field_optimization/rice_field_predictions.csv"
FAMILY = "rice_leaf_blast_family"
TRANSPOSE = Image.Transpose
ORIENTATIONS = {
    "identity": (None, False, False, False),
    "mirror_horizontal": (TRANSPOSE.FLIP_LEFT_RIGHT, False, True, False),
    "mirror_vertical": (TRANSPOSE.FLIP_TOP_BOTTOM, False, False, True),
    "rotate90": (TRANSPOSE.ROTATE_90, True, False, True),
    "rotate180": (TRANSPOSE.ROTATE_180, False, True, True),
    "rotate270": (TRANSPOSE.ROTATE_270, True, True, False),
    "transpose": (TRANSPOSE.TRANSPOSE, True, False, False),
    "transverse": (TRANSPOSE.TRANSVERSE, True, True, True),
}


def cases(annotation_dir):
    protocol = read(PLAN)
    membership = read(MEMBERSHIP)
    annotations = read(annotation_dir / "labels.json")
    if sha256(MEMBERSHIP) != protocol["sample_sha256"] or annotations["sample_sha256"] != protocol["sample_sha256"]:
        raise ValueError("The original group of development photos changed")
    eligible = {row["sha256"]: row for row in membership["records"]
                if row["screen"] == "unassigned" and row["folder_label"] in protocol["classes"]}
    labels = {row["photo_sha256"]: row for row in annotations["records"]}
    if len(labels) != len(annotations["records"]) or set(labels) != set(eligible):
        raise ValueError("Unexpected annotation membership")
    for image_id, row in eligible.items():
        path = RAW / (image_id + ".jpg")
        if sha256(path) != image_id:
            raise ValueError(f"Changed original {row['archive_member']}")
        yield row, path, labels[image_id]


def windows(image, annotated):
    width, height = image.size
    x, y, w, h = max(annotated, key=lambda box: box[2] * box[3])
    edge = min(width, height)
    size = min(edge, max(round(.35 * edge), round(3 * max(w * width, h * height))))

    def square(cx, cy):
        left = max(0, min(width - size, round(cx - size / 2)))
        top = max(0, min(height - size, round(cy - size / 2)))
        return (left, top, left + size, top + size)

    return square(x * width, y * height), square(width / 2, height / 2)


def aligned_annotations(orientation, rectangles):
    _, swap, invert_x, invert_y = ORIENTATIONS[orientation]
    output = []
    for x, y, width, height in rectangles:
        if swap:
            x, y, width, height = y, x, height, width
        output.append([1 - x if invert_x else x, 1 - y if invert_y else y, width, height])
    return output


def alignment(original, overlay):
    thumbnail = (96, 96)
    fixed = np.asarray(original.resize(thumbnail), dtype=np.float32)
    scores = []
    for name, (operation, *_) in ORIENTATIONS.items():
        aligned = overlay if operation is None else overlay.transpose(operation)
        error = np.abs(fixed - np.asarray(aligned.resize(thumbnail), dtype=np.float32)).mean()
        scores.append((float(error), name))
    (error, name), (runner_up, _) = sorted(scores)[:2]
    return name, error, runner_up - error


def review(annotation_dir, output):
    """Match all overlays and make a visual receipt before any inference."""
    protocol = read(PLAN)
    examples, statuses = {}, []
    for row, path, label in cases(annotation_dir):
        overlay = annotation_dir / label["visual_witness"]
        if sha256(overlay) != label["visual_witness_sha256"]:
            raise ValueError("The publisher alignment overlay changed")
        with Image.open(path) as image, Image.open(overlay) as published:
            original = ImageOps.exif_transpose(image).convert("RGB")
            indicated = ImageOps.exif_transpose(published).convert("RGB")
        name, error, margin = alignment(original, indicated)
        accepted = (error <= protocol["alignment"]["maximum_mean_pixel_error"]
                    and margin >= protocol["alignment"]["minimum_runner_up_gap"])
        statuses.append({"photo_sha256": row["sha256"], "condition": row["folder_label"], "orientation": name,
                         "mean_pixel_error": error, "runner_up_gap": margin, "eligible": accepted})
        if accepted:
            key = row["folder_label"], name
            if key not in examples:
                examples[key] = (row, original, indicated, aligned_annotations(name, label["annotations"]))
    side = 316
    page = Image.new("RGB", (side * 3, (side + 25) * len(examples)), "white")
    draw = ImageDraw.Draw(page)
    for i, ((_, name), (row, original, indicated, region)) in enumerate(examples.items()):
        operation = ORIENTATIONS[name][0]
        if operation is not None:
            indicated = indicated.transpose(operation)
        detected, _ = windows(original, region)
        localized = original.crop(detected)
        debug = ImageDraw.Draw(original)
        width, height = original.size
        for x, y, w, h in region:
            debug.rectangle(((x - w / 2) * width, (y - h / 2) * height,
                             (x + w / 2) * width, (y + h / 2) * height), outline="red", width=5)
        for j, (caption, image) in enumerate((("Original + coordinates", original), ("Publisher overlay", indicated),
                                             ("Crop used in the study", localized))):
            y = i * (side + 25)
            page.paste(ImageOps.contain(image, (side - 12, side)), (j * side + 6, y))
            draw.text((j * side + 6, y + side), f"{row['folder_label']}: {caption}", fill="black")
    page.save(output, quality=92)
    atomic_json(output.with_suffix(".json"), {"labels_sha256": sha256(annotation_dir / "labels.json"),
                                            "review_image_sha256": sha256(output), "records": statuses,
                                            "normalized_alignment_verified": False})


def collapse(label):
    return FAMILY if label in BLAST_FAMILY else label


def measure(records, predictions):
    truth = Counter(row["label"] for row in records)
    guess = Counter(row[predictions] for row in records)
    correct = Counter(row["label"] for row in records if row["label"] == row[predictions])
    f1 = {key: 2 * correct[key] / (support + guess[key]) for key, support in truth.items()}
    return {"support": len(records), "correct": sum(correct.values()), "macro_f1": sum(f1.values()) / len(f1),
            "correct_by_condition": {key: correct[key] for key in truth}, "support_by_condition": truth,
            "predicted_label_counts": guess, "wrong_crop": sum(not row[predictions].startswith("rice") for row in records)}


@torch.inference_mode()
def run(annotation_dir, approval, output):
    output.mkdir(parents=True, exist_ok=True)
    target = output / "result.json"
    if target.exists():
        raise FileExistsError(target)
    protocol = read(PLAN)
    matched = read(approval)
    if (matched["labels_sha256"] != sha256(annotation_dir / "labels.json")
            or not matched["normalized_alignment_verified"]):
        raise ValueError("Verify the coordinate transfer before running inference")
    orientations = {row["photo_sha256"]: row["orientation"] for row in matched["records"] if row["eligible"]}
    if sha256(REFERENCE) != protocol["automatic_reference_sha256"]:
        raise ValueError("Changed original comparison predictions")
    recorded = {row["sha256"]: row["automatic_label"] for row in rows(REFERENCE)}
    torch.set_num_threads(4)
    predictor = Predictor(ARTIFACT)
    if sha256(predictor.path) != protocol["checkpoint_sha256"] or predictor.policy["name"] != "d4_probability_mean":
        raise ValueError("The frozen deployed CNN has changed")
    side = predictor.spec["input_size"]
    rice = [i for i, label in enumerate(predictor.classes) if label.startswith("rice__")]
    records, count = [], Counter()
    for row, path, annotation in cases(annotation_dir):
        image_id = row["sha256"]
        if image_id not in orientations:
            continue
        with Image.open(path) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
        regions = aligned_annotations(orientations[image_id], annotation["annotations"])
        selected, centered = windows(rgb, regions)
        payloads = [prepare_pil(rgb.crop(region), side).tobytes() for region in (centered, selected)]
        raw = torch.frombuffer(bytearray(b"".join(payloads)), dtype=torch.uint8).reshape(2, side, side, 3)
        crop_prob = predictor.scoring_model(prepare_batch(raw, predictor.spec)).softmax(1)
        original = predictor.logits(path).softmax(1)[0]
        if predictor.classes[int(original.argmax())] != recorded[image_id]:
            raise ValueError(f"Original automatic label changed for {image_id}")
        views = {"original": original, "center_blend": .5 * (original + crop_prob[0]),
                 "lesion_blend": .5 * (original + crop_prob[1])}
        name = row["folder_label"]
        count[name] += 1
        records.append({"image_sha256": image_id, "member": row["archive_member"], "center_rectangle": str(centered),
                        "lesion_rectangle": str(selected), "day": row["filename_day"],
                        "label": FAMILY if name == "Blast" else row["label_hypothesis"],
                        **{arm: collapse(predictor.classes[int(probs.argmax())]) for arm, probs in views.items()},
                        **{arm + "_given_rice": collapse(predictor.classes[rice[int(probs[rice].argmax())]])
                           for arm, probs in views.items()}})
    gate = protocol["advance"]
    if set(count) != set(protocol["classes"]) or min(count.values()) < gate["minimum_per_condition"]:
        raise ValueError("Insufficient support after annotation restoration")
    results = {arm: {mode: measure(records, arm + suffix) for mode, suffix in
                     (("automatic", ""), ("given_rice", "_given_rice"))}
               for arm in ("original", "center_blend", "lesion_blend")}
    candidate = results["lesion_blend"]["automatic"]
    controls = [results[name]["automatic"] for name in ("original", "center_blend")]
    passed = all(candidate["macro_f1"] - control["macro_f1"] >= gate["minimum_gain_over_both"]
                 and all(correct >= control["correct_by_condition"][name] - gate["max_correct_loss_per_condition"]
                         for name, correct in candidate["correct_by_condition"].items()) for control in controls)
    predictions = output / "predictions.csv"
    write_csv(predictions, records)
    atomic_json(target, {"recorded_utc": utc_now(), "plan_sha256": sha256(PLAN), "alignment_sha256": sha256(approval),
                         "checkpoint_sha256": sha256(predictor.path), "predictions_sha256": sha256(predictions),
                         "verified_automatic_predictions": len(records), "results": results, "advance": passed,
                         "course_test_opened": False, "deployment_changed": False})
    print({name: data["automatic"]["correct"] for name, data in results.items()}, "advance", passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("review", "evaluate"))
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--alignment", type=Path)
    args = parser.parse_args()
    if args.mode == "review":
        review(args.annotations, args.output)
    elif args.alignment:
        run(args.annotations, args.alignment, args.output)
    else:
        parser.error("Evaluation requires an alignment record")
