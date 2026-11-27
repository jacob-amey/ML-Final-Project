"""Audit a small original-image sample without fetching the augmented rice archive."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from struct import unpack_from
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

from audit_field_preflight import protected_field_sources
from prepare_blight_dataset import DISTANCE, Photo, ROOT, deduplicate, filter_protected, inspect
from prepare_final_dataset import canonical_pixel_hash, file_sha256, perceptual_hashes


DOI = "10.17632/vwv3nry3wr.1"
PUBLISHER = f"https://doi.org/{DOI}"
URL = ("https://data.mendeley.com/public-files/datasets/vwv3nry3wr/files/"
       "870d94bc-4acb-4526-92a7-21a6f855b461/file_downloaded")
ARCHIVE_SIZE = 2328978900
PUBLISHED_SHA = "461156867191689bf1f42e9e90f15f410edb998986b96315689639980d901f7a"
QUOTAS = {"Healthy": 24, "Leaf Scald": 12, "Rice Blast": 12}
EXACT = {"Healthy": "rice__healthy"}


def fetch_range(start, end, path):
    length = end - start + 1
    headers = path.with_suffix(".headers")
    expected = f"content-range: bytes {start}-{end}/{ARCHIVE_SIZE}"
    for _ in range(3):
        response = subprocess.run(["curl", "-fLsS", "--retry", "1", "--max-time", "40", "--max-filesize", str(length),
                                   "-H", "Cache-Control: no-cache", "--dump-header", str(headers),
                                   "--range", f"{start}-{end}", "-o", str(path), URL], check=False)
        received = [line.lower() for line in headers.read_text().splitlines() if line.lower().startswith("content-range:")]
        if response.returncode == 0 and received and received[-1] == expected and path.stat().st_size == length:
            return path.read_bytes()
    raise ValueError(f"Publisher range failed verification at archive offsets {start}–{end} ({length} bytes)")


def restore_sample(directory):
    buffer = directory / "response.bin"
    tail = fetch_range(ARCHIVE_SIZE - 65557, ARCHIVE_SIZE - 1, buffer)
    marker = tail.rfind(b"PK\x05\x06")
    if marker < 0:
        raise ValueError("No end-of-directory record")
    _, disk, central_disk, entries, total, central_length, offset, comment = unpack_from("<4s4H2LH", tail, marker)
    if disk or central_disk or entries != total or total != 21331 or offset + central_length + 22 + comment != ARCHIVE_SIZE:
        raise ValueError("Publisher archive directory changed")
    central = fetch_range(offset, ARCHIVE_SIZE - 1, buffer)
    archive = directory / "selected.zip"
    with archive.open("wb") as sparse:
        sparse.seek(offset)
        sparse.write(central)
    folders = defaultdict(list)
    category_counts = Counter()
    with ZipFile(archive) as source:
        for member in source.infolist():
            folder = PurePosixPath(member.filename)
            if not member.is_dir() and len(folder.parts) == 4 and folder.parts[:2] == ("Rice Dataset", "Original Dataset"):
                label = folder.parts[2]
                category_counts[label] += 1
                if label in QUOTAS and folder.suffix.lower() == ".jpg":
                    folders[label].append(member)
        if not all(len(folders[key]) >= n for key, n in QUOTAS.items()):
            raise ValueError("Missing original collection members")
    photos = []
    with archive.open("r+b", buffering=0) as sparse:
        for label, amount in QUOTAS.items():
            members = sorted(folders[label], key=lambda m: sha256(f"brri-rice-intake-v1:{m.filename}".encode()).digest())[:amount]
            for member in members:
                start = member.header_offset
                end = min(offset, start + 30 + 2 * 65535 + member.compress_size) - 1
                sparse.seek(start)
                sparse.write(fetch_range(start, end, buffer))
                with ZipFile(archive) as source:
                    content = source.read(member)  # ZipFile verifies the member CRC.
                photo = Photo("brri_rifat", member.filename, PUBLISHER, EXACT.get(label, label), label,
                              "unassigned", "brri_rifat:source", "", content)
                inspect(photo)
                if not photo.reason:
                    with Image.open(BytesIO(content)) as original:
                        exif = original.getexif()
                        photo.date = str(exif.get_ifd(34665).get(36867) or exif.get(306) or "").rstrip("\0")
                        photo.device = str(exif.get(272) or "").rstrip("\0")
                        if photo.date and photo.device:
                            photo.object_id = f"{photo.device}:{photo.date}"
                photos.append((photo, member.CRC))
            print(f"Verified archive member CRCs for {amount} original {label} photos", flush=True)
    return photos, category_counts, sha256(central).hexdigest()


def protection():
    protected = protected_field_sources()
    base, master, external, raw, exact, locators, visuals, offsets = protected
    extra_hashes, extra_offsets = [], []
    training, validation = (json.loads((ROOT / "data/manifests" / f"leafcheck_rice_field_{role}_v1.json").read_text())
                            for role in ("training", "validation"))
    archive = ROOT / training["archive"]["path"]
    if file_sha256(archive) != training["archive"]["sha256"]:
        raise ValueError("Earlier rice training source archive changed")
    with ZipFile(archive) as source:
        for release, rows in ((training, training["members"]), (validation, validation["records"])):
            if release["base_fingerprint"] != base:
                raise ValueError("Earlier rice study uses a different master fingerprint")
            for row in rows:
                content = (ROOT / row["path"]).read_bytes() if "path" in row else source.read(row["member"])
                if sha256(content).hexdigest() != row["sha256"]:
                    raise ValueError(f"Changed earlier rice study image: {row['member']}")
                tag = f"earlier_rice_study:{row['member']}"
                raw.setdefault(row["sha256"], tag)
                with Image.open(BytesIO(content)) as picture:
                    rgb = ImageOps.exif_transpose(picture).convert("RGB")
                exact.setdefault(canonical_pixel_hash(rgb), tag)
                hashes = perceptual_hashes(rgb)
                extra_hashes.extend(hashes)
                extra_offsets.extend([len(locators)] * len(hashes))
                locators.append(tag)
    return (base, master, external, raw, exact, locators,
            np.concatenate((visuals, np.asarray(extra_hashes, np.uint64))),
            np.concatenate((offsets, np.asarray(extra_offsets, np.int64))))


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "preflight.json").exists():
        raise FileExistsError(output / "preflight.json")
    with TemporaryDirectory(dir=output) as temporary:
        sampled, catalog_counts, central_sha = restore_sample(Path(temporary))
    photos = [photo for photo, _ in sampled]
    protected = protection()
    filter_protected(photos, protected)
    deduplicate(photos)
    rows = []
    for photo, crc in sampled:
        name = photo.sha256 + ".jpg"
        path = output / name
        if path.exists() and file_sha256(path) != photo.sha256:
            raise ValueError(f"Existing image bytes differ: {path}")
        if not path.exists():
            path.write_bytes(photo.content)
        rows.append({"member": photo.locator, "source_label": photo.source_label, "class_name": EXACT.get(photo.source_label),
                     "sha256": photo.sha256, "member_crc32": f"{crc:08x}", "width": photo.width, "height": photo.height,
                     "exif_date": photo.date.rstrip("\0"), "camera": photo.device.rstrip("\0"),
                     "screen": photo.reason or "unassigned", "related_to": photo.related, "file": name})
    record = {"acquired_utc": datetime.now(timezone.utc).isoformat(), "publisher": PUBLISHER, "license": "CC BY 4.0", "archive_url": URL,
              "publisher_archive_size": ARCHIVE_SIZE, "publisher_archive_sha256": PUBLISHED_SHA,
              "complete_archive_fetched": False, "observed_central_directory_and_tail_sha256": central_sha,
              "master_fingerprint": protected[0], "master_rows_screened": protected[1], "overlap_radius": DISTANCE,
              "original_folder_counts": catalog_counts, "records": rows, "role": "unassigned",
              "predictions_generated": False, "augmented_members_decoded": 0}
    (output / "preflight.json").write_text(json.dumps(record, indent=2) + "\n")
    print(dict(Counter((r["source_label"], r["screen"]) for r in rows)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
