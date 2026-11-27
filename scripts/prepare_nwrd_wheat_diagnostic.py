"""Freeze a small wheat development cohort from annotated original scenes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image, ImageOps

from audit_field_preflight import protected_field_sources
from prepare_blight_dataset import DISTANCE, ROOT, Photo, deduplicate, filter_protected, inspect
from prepare_final_dataset import canonical_pixel_hash, file_sha256, perceptual_hashes


PIN = ROOT / "data/manifests/leafcheck_nwrd_wheat_source_v1.json"
LABEL = "wheat__yellow_rust"
DAY_CAP = 12


def inspect_member(path, entry, publisher, fixture):
    member = PurePosixPath(entry)
    with ZipFile(path) as archive:
        original = archive.read(entry)
        mask_bytes = archive.read(f"train/masks/{member.stem}.png")
    with Image.open(BytesIO(original)) as image, Image.open(BytesIO(mask_bytes)) as mask:
        exif = image.getexif()
        time = str(exif.get_ifd(34665).get(36867) or exif.get(306) or "").rstrip("\0")
        camera = str(exif.get(272) or "").rstrip("\0")
        day = time[:10] or "unknown"
        image_format, frames = image.format, getattr(image, "n_frames", 1)
        mask_size = list(mask.size)
        mask_problem, mask_foreground = "", None
        if image.size != mask.size or mask.mode != "L":
            mask_problem = "mask_dimensions_or_mode_mismatch"
        else:
            values = mask.histogram()
            if sum(values[1:255]) != 0:
                mask_problem = "non_binary_mask"
            else:
                mask_foreground = values[255]
        pixels = image.width * image.height
    photo = Photo("nwrd", entry, publisher, LABEL, "positive stripe-rust mask", "development", day,
                  f"nwrd:{camera}:{time}" if time and camera else "", original, date=time, device=camera)
    if image_format == "MPO" and pixels <= 25_000_000:
        # Match the site's explicit frame-zero, orientation and RGB contract.
        with Image.open(BytesIO(original)) as image:
            image.seek(0)
            rgb = ImageOps.exif_transpose(image).convert("RGB")
        photo.width, photo.height = rgb.size
        photo.sha256 = sha256(original).hexdigest()
        photo.pixel_hash = canonical_pixel_hash(rgb)
        photo.perceptual = perceptual_hashes(rgb)
    else:
        inspect(photo)
    photo.content = b""
    if not photo.reason:
        if entry == fixture:
            photo.reason = "already_replayed_upload_fixture"
        elif mask_problem:
            photo.reason = mask_problem
        elif not mask_foreground:
            photo.reason = "no_annotated_stripe_rust_pixels"
        elif day == "unknown":
            photo.reason = "no_capture_day"
        elif pixels > 25_000_000 or len(original) > 10 * 1024 * 1024:
            photo.reason = "outside_upload_bounds"
    return photo, {"member": entry, "class_name": LABEL, "date": time, "camera": camera, "group": day,
                   "sha256": photo.sha256, "size": [photo.width, photo.height], "mask_size": mask_size,
                   "format": image_format, "frames": frames,
                   "mask_pixels": mask_foreground,
                   "mask_fraction": mask_foreground / pixels if mask_foreground is not None else None,
                   "bytes": len(original)}


def build(output):
    if output.exists():
        raise FileExistsError(output)
    pin = json.loads(PIN.read_text())
    path = ROOT / pin["archive_path"]
    if path.stat().st_size != pin["archive_size"] or file_sha256(path) != pin["archive_sha256"]:
        raise ValueError("Published NWRD archive changed")
    with ZipFile(path) as archive:
        entries = sorted(item.filename for item in archive.infolist() if PurePosixPath(item.filename).parts[:2]
                         == ("train", "images") and item.filename.lower().endswith(".jpg"))
    if len(entries) != len(set(entries)) or len(entries) != pin["archive_counts"]["train_images"]:
        raise ValueError("Unexpected publisher development member count")
    with ThreadPoolExecutor(max_workers=3) as pool:
        data = list(pool.map(lambda entry: inspect_member(path, entry, pin["publisher"],
                                                         pin["camera_upload_fixture"]["member"]), entries))
    print(f"Decoded {len(data)} original train image and mask pairs. Screening existing sources.", flush=True)
    protected = protected_field_sources()
    photos = [photo for photo, _ in data]
    filter_protected(photos, protected)
    deduplicate(photos)
    support = Counter()
    accepted, excluded = [], []
    for photo, row in sorted(data, key=lambda pair: (pair[0].sha256, pair[0].locator)):
        if not photo.reason and support[photo.group] >= DAY_CAP:
            photo.reason = "capture_day_quota"
        if photo.reason:
            excluded.append({**row, "reason": photo.reason, "related": photo.related})
        else:
            support[photo.group] += 1
            accepted.append(row)
    if len(support) < 2 or len(accepted) < 12:
        raise ValueError(f"Insufficient source development support: {support}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        working = Path(temporary) / "release"
        working.mkdir()
        images = working / "images"
        images.mkdir()
        with ZipFile(path) as archive:
            for row in accepted:
                file = images / (row["sha256"] + ".jpg")
                file.write_bytes(archive.read(row["member"]))
                if file_sha256(file) != row["sha256"]:
                    raise ValueError(f"Changed archive member {row['member']}")
                row["path"] = str((output / "images" / file.name).relative_to(ROOT))
        record = {"source_pin_sha256": file_sha256(PIN), "base_fingerprint": protected[0], "capture_days": support,
                  "records": accepted, "excluded": excluded, "visual_radius": DISTANCE, "test_members_used": 0,
                  "role": "source-specific positive-mask development diagnostic only, zero training role",
                  "target": "Presence of visible stripe rust annotation in wheat scene. No healthy negatives or exclusive single-leaf labels."}
        (working / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
        working.rename(output)
    print(f"Reserved {len(accepted)} diagnostic scenes in {len(support)} recorded days", dict(Counter(
        row["reason"] for row in excluded)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.output.resolve())
