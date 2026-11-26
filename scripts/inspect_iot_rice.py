"""Screen the author-collected rice source without assigning or scoring images."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image

from audit_field_preflight import protected_field_sources
from prepare_blight_dataset import DISTANCE, ROOT, Photo, deduplicate, filter_protected, inspect
from prepare_final_dataset import file_sha256


REGISTRY = ROOT / "data/manifests"
PIN = REGISTRY / "leafcheck_iot_rice_source_v1.json"


def indexed_rice(protected):
    training = json.loads((REGISTRY / "leafcheck_rice_field_training_v1.json").read_text())
    validation = json.loads((REGISTRY / "leafcheck_rice_field_validation_v1.json").read_text())
    if any(record["base_fingerprint"] != protected[0] for record in (training, validation)):
        raise ValueError("Changed master fingerprint for the earlier rice study")
    path = ROOT / training["archive"]["path"]
    if file_sha256(path) != training["archive"]["sha256"]:
        raise ValueError("Changed earlier rice training archive")
    with ZipFile(path) as archive:
        prepared = [(row, archive.read(row["member"])) for row in training["members"]]
    prepared.extend((row, (ROOT / row["path"]).read_bytes()) for row in validation["records"])

    def inspect_protected(item):
        row, data = item
        member = row["member"]
        photo = Photo("previous_rice", member, "", row["class_name"], row["class_name"], "", "", "", data)
        inspect(photo)
        photo.content = b""
        if photo.reason or photo.sha256 != row["sha256"]:
            raise ValueError(f"Changed earlier rice study photo {member}")
        return photo

    fingerprint, count, external, raw, exact, locators, visuals, offsets = protected
    hashes, new_offsets = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for photo in pool.map(inspect_protected, prepared):
            locator = f"earlier-rice:{photo.locator}"
            raw.setdefault(photo.sha256, locator)
            exact.setdefault(photo.pixel_hash, locator)
            hashes.extend(photo.perceptual)
            new_offsets.extend([len(locators)] * len(photo.perceptual))
            locators.append(locator)
    return (fingerprint, count, external, raw, exact, locators,
            np.concatenate((visuals, np.array(hashes, dtype=np.uint64))),
            np.concatenate((offsets, np.array(new_offsets, dtype=np.int64))))


def preflight(output):
    if output.exists():
        raise FileExistsError(output)
    source = json.loads(PIN.read_text())
    path = ROOT / source["archive_path"]
    if path.stat().st_size != source["archive_size"] or file_sha256(path) != source["archive_sha256"]:
        raise ValueError("Published archive changed")
    groups, photos, rows = Counter(), [], []
    with ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("CRC check failed in the source archive")
        for entry in archive.infolist():
            member = PurePosixPath(entry.filename)
            if member.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            label = member.parent.name
            groups[label] += 1
            if label not in source["preflight_labels"]:
                continue
            data = archive.read(entry)
            with Image.open(BytesIO(data)) as image:
                exif = image.getexif()
                row = {"member": entry.filename, "label": label, "size": list(image.size),
                       "exif_date": exif.get_ifd(34665).get(36867) or exif.get(306), "exif_camera": exif.get(272)}
            exact_label = source["preflight_labels"][label]
            photo = Photo("iot_rice", entry.filename, source["publisher"], exact_label, label,
                          "unassigned", "source-only", "", data)
            inspect(photo)
            photo.content = b""
            photos.append(photo)
            rows.append(row)
    if groups != source["published_counts"]:
        raise ValueError("Unexpected count or label in the author-collected archive")
    protected = indexed_rice(protected_field_sources())
    filter_protected(photos, protected)
    deduplicate(photos)
    for row, photo in zip(rows, photos, strict=True):
        row.update(sha256=photo.sha256, exact_label=photo.class_name,
                   screen=photo.reason or "unassigned", related=photo.related)
    counts = {label: Counter(row["screen"] for row in rows if row["label"] == label)
              for label in source["preflight_labels"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"source_pin_sha256": file_sha256(PIN), "archive_counts": groups,
                                  "base_fingerprint": protected[0], "visual_radius": DISTANCE, "counts": counts,
                                  "source_role_assigned": False, "inference_run": False, "rows": rows}, indent=2) + "\n")
    print(counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    preflight(parser.parse_args().output)
