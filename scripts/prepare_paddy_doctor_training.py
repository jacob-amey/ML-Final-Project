"""Build a screened, source-separated training addition from pinned Paddy Doctor bytes."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from PIL import Image, ImageOps
import numpy as np
import pyarrow.parquet as parquet

from inspect_brri_rice_source import protection
from inspect_paddy_doctor_source import LABELS, REVISION
from prepare_blight_dataset import DISTANCE, ROOT, Photo, deduplicate, filter_protected, inspect
from prepare_final_dataset import canonical_pixel_hash, file_sha256, perceptual_hashes, write_csv


REGISTRY = ROOT / "data/manifests/leafcheck_paddy_doctor_source_v1.json"
RAW = ROOT / "data/raw/leafcheck_field_v14/rice/paddy-doctor-mirror"
PREVIEW = ROOT / "data/raw/leafcheck_field_v14/rice/paddy-doctor-preflight"
DEFAULT = ROOT / "data/processed/leafcheck_paddy_doctor_training_v1"


def fetch_files(raw):
    source = json.loads(REGISTRY.read_text())
    raw.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/datasets/{source['mirror']}/resolve/{source['mirror_revision']}"
    for data in source["files"]:
        path = raw / Path(data["name"]).name
        if not path.exists():
            with NamedTemporaryFile(dir=raw, suffix=".part") as temp:
                staged = Path(temp.name)
                subprocess.run(["curl", "-fLsS", "--retry", "3", "--max-time", "360", "--max-filesize", str(data["bytes"]),
                                f"{base}/{data['name']}", "-o", str(staged)], check=True)
                if staged.stat().st_size != data["bytes"] or file_sha256(staged) != data["sha256"]:
                    raise ValueError(f"Incorrect bytes from the registered mirror for {path.name}")
                path.hardlink_to(staged)
        if path.stat().st_size != data["bytes"] or file_sha256(path) != data["sha256"]:
            raise ValueError(f"Changed publisher file {path.name}")
        print(f"Verified {path.name}", flush=True)


def candidates(source, raw, preview):
    if source["mirror_revision"] != REVISION or source["exact_label_map"] != {v[0]: v[1] for v in LABELS.values()}:
        raise ValueError("The published label map or selected mirror revision changed")
    previous = json.loads((preview / "preflight.json").read_text())
    if previous["mirror_revision"] != REVISION or previous["model_inference_run"]:
        raise ValueError("The previous preview used a different source or contained model results")
    expected = {row["locator"]: row for row in previous["records"]}
    if len(expected) != 48:
        raise ValueError("The registered mirror preview changed")
    photos, position, preview_matches = [], 0, Counter()
    preview_differences = []
    categories = Counter()
    bins = source["ordinal_bins_per_label"]
    for data in source["files"]:
        path = raw / Path(data["name"]).name
        if path.stat().st_size != data["bytes"] or file_sha256(path) != data["sha256"]:
            raise ValueError(f"Changed publisher file {path.name}")
        with parquet.ParquetFile(path) as table:
            metadata = json.loads(table.schema_arrow.metadata[b"huggingface"])
            names = metadata["info"]["features"]["label"]["names"]
            if any(names[i] != label for i, (label, _, _) in LABELS.items()):
                raise ValueError(f"Label order changed in {path.name}")
            for batch in table.iter_batches(batch_size=64, columns=["label", "image"], use_threads=False):
                for label, picture in zip(batch.column("label"), batch.column("image"), strict=True):
                    row = f"default/train/{position}/image"
                    position += 1
                    index = label.as_py()
                    if index not in LABELS:
                        continue
                    name, target, support = LABELS[index]
                    bucket = categories[name] * bins // support
                    categories[name] += 1
                    entry = picture.as_py()
                    content = entry["bytes"]
                    photo = Photo("paddy_doctor", row, "https://doi.org/" + source["original_doi"], target, name, "train",
                                  f"paddy_doctor:{name}:ordinal{bucket:02d}", f"paddy_doctor:{entry['path']}", content)
                    inspect(photo)
                    if row in expected:
                        earlier = expected[row]
                        if earlier["class_name"] != photo.class_name or file_sha256(preview / earlier["file"]) != earlier["sha256"]:
                            raise ValueError(f"Preview identity differs for {row}")
                        if photo.sha256 == earlier["sha256"]:
                            preview_matches["raw"] += 1
                        else:
                            with Image.open(preview / earlier["file"]) as old:
                                earlier_rgb = ImageOps.exif_transpose(old).convert("RGB")
                            if canonical_pixel_hash(earlier_rgb) == photo.pixel_hash:
                                preview_matches["decoded"] += 1
                            else:
                                with Image.open(BytesIO(content)) as original:
                                    current = ImageOps.exif_transpose(original).convert("RGB")
                                if current.size != earlier_rgb.size:
                                    raise ValueError(f"Preview dimensions differ for {row}")
                                error = float(np.abs(np.asarray(current, np.int16) - np.asarray(earlier_rgb, np.int16)).mean())
                                distance = (int(photo.perceptual[0]) ^ int(perceptual_hashes(earlier_rgb)[0])).bit_count()
                                if error > 2 or distance > DISTANCE:
                                    raise ValueError(f"Preview content differs for {row}: {error:.3f} RGB error, {distance} hash bits")
                                preview_differences.append(error)
                                preview_matches["same_scene_different_encoding"] += 1
                    photos.append(photo)
        print(f"Read {position} publisher rows and screened formats in {path.name}", flush=True)
    if position != 10407 or categories != source["candidates"] or sum(preview_matches.values()) != len(expected):
        raise ValueError("The candidate totals or mirrored preview changed")
    return photos, preview_matches, max(preview_differences, default=0.0)


def build(output, raw, preview):
    if output.exists():
        raise FileExistsError(output)
    source = json.loads(REGISTRY.read_text())
    all_photos, preview_matches, max_preview_error = candidates(source, raw, preview)
    protected = protection()
    filter_protected(all_photos, protected)
    deduplicate(all_photos)
    accepted, limits, counts = [], Counter(), Counter()
    for photo in sorted(all_photos, key=lambda p: (p.sha256, p.locator)):
        if photo.reason:
            continue
        if limits[photo.group] == source["max_files_per_bin"]:
            photo.reason = "ordinal_bin_quota"
        else:
            accepted.append(photo)
            limits[photo.group] += 1
            counts[photo.class_name] += 1
    if set(counts) != set(source["exact_label_map"].values()) or min(counts.values()) < source["minimum_files_per_label"]:
        raise ValueError(f"Too few cleared originals per label: {counts}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        working = Path(temporary) / "release"
        working.mkdir()
        entries = []
        path = working / "training.zip"
        with ZipFile(path, "w") as archive:
            for photo in accepted:
                member = f"train/{photo.class_name}/{photo.sha256}{photo.extension}"
                if sha256(photo.content).hexdigest() != photo.sha256:
                    raise ValueError(f"Changed original {photo.locator}")
                archive.writestr(ZipInfo(member), photo.content)
                entries.append({"member": member, "class_name": photo.class_name, "sha256": photo.sha256,
                                "source_locator": photo.locator, "source_image_path": photo.object_id.removeprefix("paddy_doctor:"),
                                "group": photo.group})
        record = {"base_fingerprint": protected[0], "source_split": "train", "role": "experimental training only",
                  "source": "Petchiammal et al., Paddy Doctor via Project-AgML, CC BY 4.0",
                  "source_pin_sha256": file_sha256(REGISTRY), "class_names": sorted(counts),
                  "archive": {"path": str((output / path.name).relative_to(ROOT)), "sha256": file_sha256(path)},
                  "members": entries}
        (working / "train.json").write_text(json.dumps(record, indent=2) + "\n")
        rows = [{"locator": p.locator, "source_image_path": p.object_id.removeprefix("paddy_doctor:"),
                 "class_name": p.class_name, "source_label": p.source_label,
                 "group": p.group, "sha256": p.sha256, "width": p.width, "height": p.height,
                 "screen": p.reason or "included", "related_to": p.related} for p in all_photos]
        write_csv(working / "audit.csv", rows)
        audit = {"preview_identity_matches": preview_matches, "max_mean_preview_rgb_error": max_preview_error,
                 "candidate_count": len(all_photos), "included": counts,
                 "exclusions": Counter(p.reason for p in all_photos if p.reason), "ordinal_group_counts": limits,
                 "visual_distance": DISTANCE, "training_manifest_sha256": file_sha256(working / "train.json"),
                 "audit_csv_sha256": file_sha256(working / "audit.csv"), "model_inference_run": False,
                 "group_limit": "Ordinal bins distribute the sample across source order. Physical capture groups remain unverified."}
        (working / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        working.rename(output)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default=RAW, type=Path)
    parser.add_argument("--preview", default=PREVIEW, type=Path)
    parser.add_argument("--output", default=DEFAULT, type=Path)
    parser.add_argument("--fetch", action="store_true", help="Restore the two pinned publisher mirror files before building")
    args = parser.parse_args()
    if args.fetch:
        fetch_files(args.raw)
    build(args.output.resolve(), args.raw, args.preview)
