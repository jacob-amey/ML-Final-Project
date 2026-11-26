"""Audit original wheat labels, capture dates and overlap before choosing a role."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image

from audit_field_preflight import protected_field_sources
from prepare_blight_dataset import ROOT, Photo, deduplicate, filter_protected, inspect
from prepare_final_dataset import file_sha256


PIN = ROOT / "data/manifests/leafcheck_holeta_wheat_source_v1.json"
LABELS = {"healthy": "wheat__healthy", "strip rust": "wheat__yellow_rust", "septoria": "septoria_family_only"}


def header(folder, path):
    label = path.parent.name.strip().replace("_", " ").casefold().replace("stripe rust", "strip rust")
    if label not in LABELS:
        raise ValueError(f"Unrecognized publisher folder: {path.parent.name}")
    with Image.open(path) as image:
        exif = image.getexif()
        captured = str(exif.get_ifd(34665).get(36867) or exif.get(306) or "").rstrip("\0")
        return {"label": label, "class_name": LABELS[label], "member": str(path.relative_to(folder)),
                "capture_time": captured, "camera": str(exif.get(272) or "").rstrip("\0"),
                "size": list(image.size), "format": image.format}


def run(folder, output):
    if output.exists():
        raise FileExistsError(output)
    pin = json.loads(PIN.read_text())
    archive = ROOT / pin["archive_path"]
    if archive.stat().st_size != pin["archive_size"] or file_sha256(archive) != pin["archive_sha256"]:
        raise ValueError("Publisher archive bytes changed")
    members = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
                     and not any(part.startswith(".") for part in p.relative_to(folder).parts))
    inventory = [header(folder, path) for path in members]
    counts = Counter(row["label"] for row in inventory)
    if counts != pin["published_counts"]:
        raise ValueError(f"Publisher catalog and extracted folder counts disagree: {counts}")
    protected = protected_field_sources()
    known = protected[3]
    for row in inventory:
        row["sha256"] = file_sha256(folder / row["member"])
        row["known_raw_match"] = known.get(row["sha256"])
    days, cameras = defaultdict(Counter), defaultdict(Counter)
    for row in inventory:
        days[row["label"]][row["capture_time"][:10] or "unknown"] += 1
        cameras[row["label"]][row["camera"] or "unknown"] += 1
    selected = []
    for label in LABELS:
        by_date = Counter()
        ranked = sorted((row for row in inventory if row["label"] == label),
                        key=lambda row: sha256(row["member"].encode()).digest())
        for row in ranked:
            day = row["capture_time"][:10] or "unknown"
            if by_date[day] < 4:
                selected.append(row)
                by_date[day] += 1
            if sum(by_date.values()) == 12:
                break

    def probe(row):
        photo = Photo("holeta-wheat", row["member"], pin["publisher"], row["class_name"], row["label"],
                      "unassigned", row["capture_time"][:10] or "unknown", "", b"",
                      date=row["capture_time"], device=row["camera"])
        if row["known_raw_match"]:
            photo.sha256 = row["sha256"]
            photo.reason, photo.related = "existing_raw_match", row["known_raw_match"]
        else:
            photo.content = (folder / row["member"]).read_bytes()
            inspect(photo)
            if photo.sha256 != row["sha256"]:
                raise ValueError(f"Image changed during preflight: {row['member']}")
            photo.content = b""
        return photo

    with ThreadPoolExecutor(max_workers=3) as pool:
        photos = list(pool.map(probe, selected))
    filter_protected(photos, protected)
    deduplicate(photos)
    records = [{**row, "sha256": photo.sha256, "screen": photo.reason or "unassigned", "related": photo.related}
               for row, photo in zip(selected, photos, strict=True)]
    output.parent.mkdir(parents=True, exist_ok=True)
    exact = Counter(row["label"] for row in inventory if row["known_raw_match"])
    receipt = {"source_pin_sha256": file_sha256(PIN), "base_fingerprint": protected[0], "counts": counts,
               "days": days, "cameras": cameras, "archive_members": inventory,
               "known_raw_matches_by_label": exact,
               "sample_selection": "Up to 12 per source label, at most four per EXIF day, ordered by SHA-256 of member path.",
               "sample": records, "source_role_assigned": False, "inference_run": False}
    output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(days, cameras, exact, Counter(row["screen"] for row in records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extracted", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.extracted.resolve(), args.output)
