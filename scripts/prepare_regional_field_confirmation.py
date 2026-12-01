"""Prepare a blind two-label maize confirmation cohort from FieldMaizeLeaf-8."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import zlib

from leafcheck.common import atomic_json, sha256, utc_now, write_csv

LABELS = {"Healthy Leaf": "corn__healthy", "Northern Leaf Blight": "corn__northern_leaf_blight"}
SOURCE = "https://zenodo.org/records/22162541"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "tools", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    sys.path[:0] = [str(args.tools), str(Path(__file__).parent)]
    from fetch_upstate_intake import EXTENSIONS, archive_members, archive_sample, make_row, ranked
    from build_combined_dataset import add_protected
    from build_upstate_v2 import extend_protection
    from prepare_blight_dataset import Photo, deduplicate, filter_protected, inspect, protected_hashes, DISTANCE
    from prepare_final_dataset import perceptual_hashes

    publisher = json.loads((out / "zenodo.json").read_text())
    if publisher["id"] != 22162541 or publisher["metadata"]["license"]["id"] != "cc-by-4.0":
        raise ValueError("Unexpected source identity")
    (out / "registration.json").exists() or atomic_json(out / "registration.json", {
        "registered_utc": utc_now(), "source": SOURCE, "label_map": LABELS, "sample_limit_per_label": 24,
        "role": "External final confirmation only. All 125 predictions stay eligible. Macro F1 averaged over the two represented labels.",
        "selection_exposure": "No model predictions or scores are allowed until after the regional weights and score policy freeze.",
        "inclusion": "Deterministic archive-member sample, same-label deduplication, exact and conservative perceptual match exclusion against protected inventories.",
    })
    asset = publisher["files"][0]
    url = asset["links"]["self"] + "?download=1"
    missing = []
    try:
        rows = archive_sample(out, url, asset["size"], SOURCE, "CC BY 4.0", lambda p: LABELS.get(p.parent.name), 24)
    except (subprocess.CalledProcessError, ValueError):
        entries, _, _ = archive_members(out, url, asset["size"])
        rows = []
        for folder, label in LABELS.items():
            eligible = [entry for entry in entries if Path(entry.filename).parent.name == folder
                        and Path(entry.filename).suffix.lower() in EXTENSIONS]
            sample = sorted(eligible, key=lambda x: ranked(SOURCE, label, x.filename))[:24]
            for entry in sample:
                path = out / "images" / label / Path(entry.filename).name
                if not path.is_file() or path.stat().st_size != entry.file_size or zlib.crc32(path.read_bytes()) != entry.CRC:
                    missing.append(entry.filename)
                    continue
                rows.append(make_row(out, path, label, folder, entry.filename, SOURCE, url, "CC BY 4.0"))
        if any(sum(row["class_name"] == label for row in rows) < 12 for label in LABELS.values()):
            raise
    candidates = []
    for row in rows:
        photo = Photo("fieldmaizeleaf8", row["source_locator"], SOURCE, row["class_name"], row["source_label"],
                      "external", "single_publisher", "", (out / row["path"]).read_bytes())
        inspect(photo)
        if photo.sha256 != row["sha256"]:
            raise ValueError("Downloaded photo bytes changed")
        photo.content = b""
        candidates.append(photo)
    project = Path(__file__).resolve().parents[1]
    protection, _, unavailable = add_protected(project, protected_hashes(), perceptual_hashes)
    protection, parent_count = extend_protection(project, args.dataset, protection, perceptual_hashes)
    filter_protected(candidates, protection)
    deduplicate(candidates)
    audit = [
        {**row, "status": photo.reason or "included", "pixel_d4_sha256": photo.pixel_hash,
         "capture_time": photo.date.rstrip("\0"), "match": photo.related}
        for row, photo in zip(rows, candidates, strict=True)
    ]
    source = out / "manifest.csv"
    write_csv(source, audit)
    counts = Counter(row["class_name"] for row in audit if row["status"] == "included")
    if set(counts) != set(LABELS.values()):
        raise ValueError("External confirmation no longer covers both registered conditions")
    atomic_json(out / "field_freeze.json", {
        "manifest_sha256": sha256(source), "dataset_fingerprint": json.loads((args.dataset / "release.json").read_text())["fingerprint"],
        "source": SOURCE, "license": "CC BY 4.0", "original_archive": asset["key"], "counts": dict(counts),
        "registered_members_not_downloaded": missing,
        "original_audit_rows": protection[1], "additional_regional_rows": parent_count,
        "unavailable_protected_visuals": unavailable, "phash_distance": DISTANCE,
        "limitations": "One publisher region; specimen independence and family not guaranteed. JPEG edits can evade near-duplicate screening.",
    })
    print(dict(counts), flush=True)


if __name__ == "__main__":
    main()
