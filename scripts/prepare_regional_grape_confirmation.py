"""Register and screen independent Portugal vineyard photos without running a model."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

from leafcheck.common import atomic_json, sha256, utc_now, write_csv

RECORD = 17343474
SOURCE = f"https://zenodo.org/records/{RECORD}"
CLASSES = {"Healthy": "grape__healthy", "Esca Complex": "grape__black_measles", "Downy Mildew": "grape__downy_mildew",
           "Powdery Mildew": "unsupported__grape_powdery_mildew", "Erineum Mite": "unsupported__grape_erineum_mite"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("regional", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    sys.path[:0] = [str(args.regional / "tools"), str(Path(__file__).parent)]
    from fetch_upstate_intake import EXTENSIONS, archive_members, archive_sample, ranked
    from build_combined_dataset import add_protected
    from build_upstate_v2 import extend_protection
    from prepare_blight_dataset import Photo, deduplicate, filter_protected, inspect, protected_hashes, DISTANCE
    from prepare_final_dataset import perceptual_hashes

    if (out / "field_freeze.json").exists():
        if json.loads((out / "field_freeze.json").read_text())["manifest_sha256"] != sha256(out / "manifest.csv"):
            raise ValueError("Previously registered field membership changed")
        return
    publisher = json.loads((out / "zenodo.json").read_text())
    if publisher["id"] != RECORD or publisher["metadata"]["license"]["id"] != "cc-by-4.0":
        raise ValueError("Expected the CC BY 4.0 original publisher record")
    asset = min(publisher["files"], key=lambda row: row["size"])
    url = asset["links"]["self"] + "?download=1"
    entries, _, _ = archive_members(out, url, asset["size"])
    dates = defaultdict(lambda: defaultdict(list))
    for entry in entries:
        p = Path(entry.filename)
        match = re.match(r"^IMG_(\d{8})_", p.name)
        if p.parent.name in CLASSES and match and p.suffix.lower() in EXTENSIONS:
            dates[CLASSES[p.parent.name]][match[1]].append(entry.filename)
    selected = {}
    for label in CLASSES.values():
        groups = sorted(dates[label].items(), key=lambda pair: ranked(SOURCE, label, pair[0]))
        ordered = [sorted(files, key=lambda name: ranked(SOURCE, label, name)) for _, files in groups]
        paired = sorted((offset, group, name) for group, files in enumerate(ordered) for offset, name in enumerate(files))
        limit = 12 if label.startswith("unsupported__") else 24
        if len(paired) < limit:
            raise ValueError(f"Insufficient candidate records for {label}")
        selected.update({name: label for _, _, name in paired[:limit]})
    registration = out / "registration.json"
    if registration.exists():
        if json.loads(registration.read_text())["selected"] != selected:
            raise ValueError("Result-independent sample changed after registration")
    else:
        atomic_json(registration, {"registered_utc": utc_now(), "source": SOURCE, "license": "CC BY 4.0", "selected": selected,
                                   "label_map": CLASSES,
                                   "scope": "Evaluate only after the development champion is frozen. All 125 outputs remain eligible. Unsupported diagnoses are separate functional probes."})
    rows = archive_sample(out, url, asset["size"], SOURCE, "CC BY 4.0", lambda path: selected.get(str(path)), 24)
    study = args.regional / "dataset/leafcheck_upstate_master_v2"
    project = Path(__file__).resolve().parents[1]
    protection, _, unavailable = add_protected(project, protected_hashes(), perceptual_hashes)
    protection, parent_count = extend_protection(project, study, protection, perceptual_hashes)
    photos = []
    for row in rows:
        photo = Photo("portugal_vineyard", row["source_locator"], SOURCE, row["class_name"], row["source_label"],
                      "external", "single_publisher", "", (out / row["path"]).read_bytes())
        inspect(photo)
        if photo.sha256 != row["sha256"]:
            raise ValueError("Downloaded image bytes differ")
        photo.content = b""
        photos.append(photo)
    filter_protected(photos, protection)
    deduplicate(photos)
    audited = [{**row, "status": photo.reason or "included", "pixel_d4_sha256": photo.pixel_hash,
                "capture_date_proxy": Path(row["source_locator"]).name.split("_")[1], "match": photo.related}
               for row, photo in zip(rows, photos, strict=True)]
    counts = Counter(row["class_name"] for row in audited if row["status"] == "included")
    if any(counts[label] < 6 for label in CLASSES.values()):
        raise ValueError(f"Insufficient retained samples: {counts}")
    manifest = out / "manifest.csv"
    write_csv(manifest, audited)
    atomic_json(out / "field_freeze.json", {"frozen_utc": utc_now(), "manifest_sha256": sha256(manifest),
                "registration_sha256": sha256(registration), "source": SOURCE, "counts": dict(counts),
                "dataset_fingerprint": json.loads((study / "release.json").read_text())["fingerprint"],
                "protected_original_rows": protection[1], "additional_regional_rows": parent_count,
                "phash_distance": DISTANCE, "unavailable_protected_visuals": unavailable,
                "limitations": "Publisher visual labels from one region. Collection-date proxy cannot identify individual vines. Three represented diagnoses and two unsupported conditions."})
    print(dict(counts), flush=True)


if __name__ == "__main__":
    main()
