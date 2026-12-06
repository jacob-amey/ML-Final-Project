"""Audit separately published rice photos before assigning a training or evaluation role."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import subprocess
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from inspect_brri_rice_source import protection
from prepare_blight_dataset import DISTANCE, ROOT, Photo, deduplicate, filter_protected, inspect
from prepare_final_dataset import canonical_pixel_hash, file_sha256, perceptual_hashes, read_csv, write_csv
from prepare_okara_holdout import extend_protected
from prepare_rice_source_mix import PADDY, registry, source_archive
from prepare_tom2024 import check_bytes, fetch_registered_images, local_path


PIN = ROOT / "data/manifests/leafcheck_rice_multiregion_preflight_v1.json"
RAW = ROOT / "data/raw/leafcheck_field_v14/rice"
OUTPUT = ROOT / "runs/field_v14/rice-multiregion"


def verify_archive(path, pin):
    with path.open("rb") as stream:
        actual = file_digest(stream, "md5").hexdigest()
    if actual != pin["md5"] or path.stat().st_size != pin["bytes"]:
        raise ValueError(f"Publisher size or MD5 changed for {path}")


def original_sources(pin, fetch):
    makeni = pin["makeni"]
    for entry in makeni["archives"]:
        path = RAW / "makeni" / entry["path"]
        if fetch and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".zip.part")
            if not partial.exists() or partial.stat().st_size != entry["bytes"]:
                subprocess.run(
                    ["curl", "-fLsS", "--continue-at", "-", "--max-time", "600",
                     "--max-filesize", str(entry["bytes"]), entry["url"], "-o", str(partial)],
                    check=True,
                )
            verify_archive(partial, entry)
            partial.rename(path)
        verify_archive(path, entry)
        with ZipFile(path) as archive:
            members = [m for m in archive.infolist() if not m.is_dir()
                       and PurePosixPath(m.filename).suffix.lower() in {".jpg", ".jpeg", ".png"}]
            if (not members or len({m.filename for m in members}) != len(members)
                    or any(not 0 < m.file_size <= 30_000_000 for m in members)):
                raise ValueError(f"Unexpected original photo directory in {path}")
            for member in sorted(members, key=lambda m: m.filename):
                yield Photo("makeni", member.filename, entry["url"], entry["class_name"],
                            entry["class_name"], "unassigned", "", "", archive.read(member))

    dhan = pin["dhan_shomadhan"]
    path = ROOT / dhan["registry"]
    if file_sha256(path) != dhan["registry_sha256"]:
        raise ValueError("Changed Dhan-Shomadhan registry")
    raw = RAW / "dhan-shomadhan"
    if fetch:
        fetch_registered_images(path, raw)
    rows = read_csv(path)
    if Counter(row["class_name"] for row in rows) != dhan["counts"]:
        raise ValueError("Changed Dhan-Shomadhan field counts")
    for row in rows:
        content = local_path(row, raw).read_bytes()
        check_bytes(content, row)
        source = f"{row['source_folder']}/{row['filename']}:{row['file_id']}"
        yield Photo("dhan_shomadhan", source, row["url"], row["class_name"],
                    row["source_folder"].rsplit("/", 1)[-1], "unassigned", "", "", content)


def prior_hashes():
    coffee = "leafcheck_decafia_v2"
    protected = extend_protected(protection(), ROOT / "data/processed" / coffee,
                                 ROOT / "data/manifests" / f"{coffee}_release.json")
    base, master, external, raw, exact, locators, visuals, offsets = protected
    paddy = registry("leafcheck_paddy_doctor_training_v1.json", PADDY)
    if paddy["base_fingerprint"] != base:
        raise ValueError("Paddy Doctor uses a different master release")
    extra_hashes, extra_offsets = [], []
    with source_archive(paddy) as archive:
        for row in paddy["members"]:
            content = archive.read(row["member"])
            if sha256(content).hexdigest() != row["sha256"]:
                raise ValueError(f"Changed prior training original {row['member']}")
            tag = "paddy_doctor:" + row["source_locator"]
            raw.setdefault(row["sha256"], tag)
            with Image.open(BytesIO(content)) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
            exact.setdefault(canonical_pixel_hash(image), tag)
            hashes = perceptual_hashes(image)
            extra_offsets.extend([len(locators)] * len(hashes))
            extra_hashes.extend(hashes)
            locators.append(tag)
    return (base, master, external, raw, exact, locators, np.concatenate((visuals, np.asarray(extra_hashes, np.uint64))),
            np.concatenate((offsets, np.asarray(extra_offsets, np.int64))))


def original_metadata(photo):
    inspect(photo)
    if photo.reason:
        return
    with Image.open(BytesIO(photo.content)) as original:
        exif = original.getexif()
        photo.date = str(exif.get_ifd(34665).get(36867) or exif.get(306) or "").rstrip("\0")
        photo.device = str(exif.get(272) or "").rstrip("\0")
    day = photo.date.split()[0] if photo.date.strip() else "unknown"
    photo.group = f"{photo.source}:day:{day}"
    if photo.date and photo.device:
        photo.object_id = f"{photo.source}:{photo.device}:{photo.date}"


def contact_sheet(output, groups):
    sheet = Image.new("RGB", (1100, 180 * len(groups)), "#f4f4f4")
    draw = ImageDraw.Draw(sheet)
    for row, ((source, label), photos) in enumerate(sorted(groups.items())):
        choose = sorted((p for p in photos if not p.reason), key=lambda p: p.sha256)[:6]
        draw.text((12, 180 * row + 6), f"{source} / {label}", fill="#181818")
        for column, photo in enumerate(choose):
            with Image.open(BytesIO(photo.content)) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
            image.thumbnail((171, 130))
            x, y = 12 + 181 * column, 180 * row + 24
            sheet.paste(image, (x, y))
            draw.text((x, y + 132), photo.sha256[:10], fill="#181818")
    sheet.save(output)


def audit(output, fetch):
    if output.exists():
        raise FileExistsError(output)
    pin = json.loads(PIN.read_text())
    photos = []
    for photo in original_sources(pin, fetch):
        original_metadata(photo)
        photos.append(photo)
    protected = prior_hashes()
    filter_protected(photos, protected)
    deduplicate(photos)
    output.mkdir(parents=True, exist_ok=False)
    rows = output / "preflight.csv"
    write_csv(rows, [{"source": p.source, "locator": p.locator, "class_name": p.class_name, "sha256": p.sha256,
                      "decoded_d4_sha256": p.pixel_hash, "width": p.width, "height": p.height,
                      "exif_time": p.date, "camera": p.device, "group": p.group,
                      "screen": p.reason or "cleared_hash_screen", "related": p.related} for p in photos])
    groups = defaultdict(list)
    for photo in photos:
        groups[photo.source, photo.class_name].append(photo)
    sheet = output / "contact.png"
    contact_sheet(sheet, groups)
    summary = {}
    for (source, label), members in sorted(groups.items()):
        included = [p for p in members if not p.reason]
        summary[f"{source}/{label}"] = {
            "listed_images": len(members), "cleared_hash_screen": len(included),
            "exclusions": Counter(p.reason for p in members if p.reason),
            "cleared_exif_capture_days": Counter(p.group.rsplit(":day:", 1)[1] for p in included),
            "cleared_cameras": Counter(p.device or "unknown" for p in included),
            "cleared_uploads_at_most_25mp_and_10mib": sum(
                p.width * p.height <= 25_000_000 and len(p.content) <= 10 * 1024 * 1024 for p in included),
        }
    result = {
        "source_registry_sha256": file_sha256(PIN), "master_fingerprint": protected[0],
        "master_catalog_rows_screened": protected[1], "visual_hash_distance": DISTANCE,
        "paddy_doctor_originals_screened": 800, "earlier_rice_training_and_development_screened": 632,
        "makeni_archive_sha256": {entry["path"]: file_sha256(RAW / "makeni" / entry["path"])
                                  for entry in pin["makeni"]["archives"]},
        "screen_sha256": file_sha256(rows), "originals_by_source_and_label": summary,
        "split_assigned": False, "photos_admitted": 0, "model_inference_run": False,
    }
    (output / "preflight.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    arguments = parser.parse_args()
    audit(arguments.output, arguments.fetch)
