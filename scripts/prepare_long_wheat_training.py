"""Restore and screen the Long wheat collection for a training-only trial."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5, sha256
import json
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps

from audit_field_preflight import protected_field_sources
from prepare_final_dataset import canonical_pixel_hash, file_sha256, perceptual_hashes, write_csv
from prepare_tom2024 import MANIFESTS, ROOT, build_registered_release, local_path


NAME = "leafcheck_long_wheat_training_v1"
PIN = MANIFESTS / f"{NAME}_source.json"
NUST = MANIFESTS / "leafcheck_nwrd_wheat_diagnostic_v1.json"
RAW = ROOT / "data/raw/leafcheck_field_v14/wheat"
DEFAULT = ROOT / "data/processed" / NAME
COUNTS = {"BrownRust": 128, "Healthy": 122, "YellowRust": 239}
LABELS = {"BrownRust": "wheat__brown_rust", "Healthy": "wheat__healthy", "YellowRust": "wheat__yellow_rust"}
DOI = "10.5281/zenodo.7307816"
API = "https://zenodo.org/api/records/7307816"


def register(catalog_path, preflight_path):
    catalog = json.loads(catalog_path.read_text())
    preflight = json.loads(preflight_path.read_text())
    if (catalog.get("doi") != DOI or catalog["metadata"]["license"]["id"] != "cc-by-4.0"
            or len(catalog["files"]) != 999 or preflight["model_inference_run"]):
        raise ValueError("The confirmed publisher release or intake changed")
    known = {row["member"]: row for row in preflight["sample"]}
    selected = []
    for item in sorted(catalog["files"], key=lambda item: item["key"]):
        name = item["key"]
        match = re.fullmatch(r"(BrownRust|Healthy|YellowRust)\d+\.png", name)
        if not match:
            continue
        label = match[1]
        url = f"{API}/files/{name}/content"
        if item["links"]["self"] != url or not re.fullmatch(r"md5:[0-9a-f]{32}", item["checksum"]):
            raise ValueError(f"Unexpected publisher URL or checksum for {name}")
        observed = known.get(name)
        if observed and (observed["publisher_checksum"] != item["checksum"] or observed["url"] != url):
            raise ValueError(f"Preview and full catalog disagree for {name}")
        selected.append({"file_id": Path(name).stem, "filename": name, "source_folder": label,
                         "class_name": LABELS[label], "size": item["size"], "url": url,
                         "publisher_checksum": item["checksum"], "preview_sha256": observed["sha256"] if observed else ""})
    if (Counter(row["source_folder"] for row in selected) != COUNTS
            or len({row["file_id"] for row in selected}) != sum(COUNTS.values())
            or sum(bool(row["preview_sha256"]) for row in selected) != len(known)):
        raise ValueError("Unexpected candidate membership")
    record = {"version": NAME, "publisher": f"https://doi.org/{DOI}", "publication": "https://doi.org/10.1111/ppa.13684",
              "license": "CC BY 4.0", "label_map": LABELS, "catalog_sha256": file_sha256(catalog_path),
              "preflight_sha256": file_sha256(preflight_path), "nust_manifest_sha256": file_sha256(NUST),
              "role": "Training-only source in a matched experiment. No within-source validation or test split.",
              "limitation": "The PNG preview has no capture day or plant metadata. Screen for repeats and keep the whole collection in one role.",
              "files": selected}
    with PIN.open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    print(f"Registered {len(selected)} publisher files in {PIN}", flush=True)


def verified_digest(path, row):
    content = path.read_bytes()
    digest = sha256(content).hexdigest()
    if (len(content) != row["size"] or "md5:" + md5(content, usedforsecurity=False).hexdigest() != row["publisher_checksum"]
            or (row["preview_sha256"] and digest != row["preview_sha256"])):
        raise ValueError(f"Publisher bytes changed for {row['filename']}")
    return digest


def fetch_file(row, raw):
    destination = local_path(row, raw)
    if destination.exists():
        verified_digest(destination, row)
        return
    with NamedTemporaryFile(dir=raw, suffix=".part") as temp:
        staged = Path(temp.name)
        preview = RAW / "long-small-preflight" / row["filename"]
        if preview.is_file():
            staged.write_bytes(preview.read_bytes())
        else:
            subprocess.run(["curl", "-fLSs", "--retry", "4", "--max-time", "60", "--retry-max-time", "180",
                            row["url"], "-o", str(staged)], check=True)
        verified_digest(staged, row)
        try:
            destination.hardlink_to(staged)
        except FileExistsError:
            verified_digest(destination, row)


def protection():
    fingerprint, count, external, raw, exact, locators, visuals, offsets = protected_field_sources()
    source = json.loads(PIN.read_text())
    if file_sha256(NUST) != source["nust_manifest_sha256"]:
        raise ValueError("The independent NUST development membership changed")
    nwrd = json.loads(NUST.read_text())
    if nwrd["base_fingerprint"] != fingerprint:
        raise ValueError("The NUST development data come from a different master release")
    for row in nwrd["records"] + nwrd["excluded"]:
        raw.setdefault(row["sha256"], "nust:" + row["member"])
    added, new_offsets = [], []
    for row in nwrd["records"]:
        path = ROOT / row["path"]
        if file_sha256(path) != row["sha256"]:
            raise ValueError(f"The NUST diagnostic original changed: {row['member']}")
        with Image.open(path) as original:
            rgb = ImageOps.exif_transpose(original).convert("RGB")
        locator = "nust:" + row["member"]
        exact.setdefault(canonical_pixel_hash(rgb), locator)
        hashes = perceptual_hashes(rgb)
        new_offsets.extend([len(locators)] * len(hashes))
        added.extend(hashes)
        locators.append(locator)
    return (fingerprint, count, external, raw, exact, locators,
            np.concatenate((visuals, np.asarray(added, dtype=np.uint64))),
            np.concatenate((offsets, np.asarray(new_offsets, dtype=np.int64))))


def build(raw, output):
    source = json.loads(PIN.read_text())
    rows = [{**row, "sha256": verified_digest(local_path(row, raw), row)} for row in source["files"]]
    with TemporaryDirectory() as directory:
        registry = Path(directory) / "verified_files.csv"
        write_csv(registry, rows)
        build_registered_release(output, registry, PIN, raw, "long_wheat", "train", protection)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "fetch", "build"))
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--raw", type=Path, default=RAW / "long-small-train")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.action == "register":
        if not args.catalog or not args.preflight:
            parser.error("register requires --catalog and --preflight")
        register(args.catalog, args.preflight)
    elif args.action == "fetch":
        args.raw.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(4) as pool:
            files = json.loads(PIN.read_text())["files"]
            for count, _ in enumerate(pool.map(lambda row: fetch_file(row, args.raw), files), 1):
                if count % 50 == 0 or count == len(files):
                    print(f"Verified {count}/{len(files)} publisher files", flush=True)
    else:
        build(args.raw, args.output)
