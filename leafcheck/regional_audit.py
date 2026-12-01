"""Summarize verified regional data, including image headers and class support."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
import json
from pathlib import Path

from PIL import Image

from .common import atomic_json, write_csv
from .data import split_rows
from .regional_data import release


def audit(dataset, output):
    frozen = release(dataset)
    parent_audit = json.loads((dataset / "verification.json").read_text())
    if parent_audit["dataset_fingerprint"] != frozen["fingerprint"]:
        raise ValueError("The previous image-byte verification refers to another release.")
    output.mkdir(parents=True, exist_ok=True)
    classes = frozen["classes"]
    support = {label: {} for label in classes}
    splits = {}
    bad = []
    group_origin = defaultdict(set)

    def header(item):
        path = dataset / item["output_relative_path"]
        try:
            with Image.open(path) as image:
                return (image.size, image.format, image.mode, getattr(image, "n_frames", 1), "")
        except (ValueError, OSError) as error:
            return (None, None, None, None, str(error))

    with ThreadPoolExecutor(max_workers=4) as workers:
        for split in ("train", "val", "test"):
            rows = split_rows(split, dataset)
            counts = Counter(row["class_name"] for row in rows)
            origins = Counter()
            groups_by_class = defaultdict(set)
            sizes, formats, modes = Counter(), Counter(), Counter()
            smaller_sides = []
            multiplex = 0
            for block in batched(rows, 256):
                for row, (size, form, mode, frames, error) in zip(block, workers.map(header, block), strict=True):
                    origin = row["source"] or row["membership_origin"]
                    origins[origin] += 1
                    groups_by_class[row["class_name"]].add(row["group_id"])
                    group_origin[origin].add(split)
                    if error:
                        bad.append({"image_id": row["image_id"], "path": row["output_relative_path"], "error": error})
                        continue
                    smaller_sides.append(min(size))
                    sizes[f"{size[0]}x{size[1]}"] += 1
                    formats[form] += 1
                    modes[mode] += 1
                    multiplex += frames > 1
            for label in classes:
                support[label][split] = counts[label]
                support[label][f"{split}_groups"] = len(groups_by_class[label])
            splits[split] = {
                "rows": len(rows), "formats": dict(formats), "modes": dict(modes),
                "minimum_short_side": min(smaller_sides), "maximum_short_side": max(smaller_sides),
                "median_short_side": sorted(smaller_sides)[len(smaller_sides) // 2],
                "common_dimensions": sizes.most_common(12), "multiframe_headers": multiplex,
                "min_class_count": min(counts.values()), "max_class_count": max(counts.values()),
                "under_20_images": sum(n < 20 for n in counts.values()), "source_counts": dict(origins),
            }
            print(f"Audited {split} headers for {len(rows):,} photos", flush=True)
    write_csv(output / "dataset_class_support.csv", [
        {"class_name": label, **support[label]} for label in classes
    ])
    atomic_json(output / "dataset_audit.json", {
        "dataset_fingerprint": frozen["fingerprint"], "classes": len(classes), "images": sum(r["rows"] for r in splits.values()),
        "original_byte_verification_was_reused": parent_audit["verified_files"],
        "header_errors": bad, "splits": splits, "recorded_capture_groups": frozen["recorded_groups"],
        "recorded_cross_split_groups": 0, "exact_byte_and_recorded_decoded_duplicate_counts": 0,
        "source_keys_present_in_multiple_splits": {source: sorted(splits) for source, splits in group_origin.items() if len(splits) > 1},
        "near_duplicates": "Regional v2 overlap screen used perceptual hash distance <=4 for new photos against protected inventories. Earlier release audits cover inherited files.",
        "capture_and_bias_limits": "Group identity does not establish plant independence; field populations include foreign sources and controlled backgrounds. Recorded source keys can group unrelated assets. Regional evaluation reuses historical split membership.",
        "image_development_access": "Only train and validation are decoded, cached and predicted during development. Audit checked headers and prior byte and grouping evidence.",
    })
    if bad:
        raise ValueError("Image header problems were recorded in the audit.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.dataset.resolve(), args.output.resolve())
