"""Screen a pinned RGB preview from the open-access Paddy Doctor collection."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from PIL import Image

from inspect_brri_rice_source import protection
from prepare_blight_dataset import DISTANCE, Photo, deduplicate, filter_protected, inspect
from prepare_final_dataset import file_sha256


REPO = "Project-AgML/paddy_disease_classification"
REVISION = "e7cd4e729b637a24d3b66fbf3cf2ead4761d5c33"
DOI = "10.21227/hz4v-af08"
DATASET_API = "https://datasets-server.huggingface.co"
MIRROR_API = f"https://huggingface.co/api/datasets/{REPO}"
LABELS = {4: ("brown_spot", "rice__brown_spot", 965), 8: ("normal", "rice__healthy", 1764)}
BINS = 8
ROWS_PER_BIN = 3


def fetch(url, limit=1_000_000):
    with urlopen(Request(url, headers={"User-Agent": "LeafCheck dataset intake"}), timeout=30) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("The publisher response exceeds the preflight size limit")
    return data


def json_response(url):
    return json.loads(fetch(url))


def load_window(arguments):
    index, bin_number = arguments
    label, target, count = LABELS[index]
    start, end = (count * bin_number) // BINS, (count * (bin_number + 1)) // BINS
    seed = int.from_bytes(sha256(f"paddy-doctor-v1:{label}:{bin_number}".encode()).digest()[:8], "big")
    offset = start + seed % (end - start - ROWS_PER_BIN + 1)
    query = urlencode({"dataset": REPO, "config": "default", "split": "train", "where": f'"label"={index}',
                       "length": ROWS_PER_BIN, "offset": offset})
    window = json_response(f"{DATASET_API}/filter?{query}")
    class_feature = next(f for f in window["features"] if f["name"] == "label")
    if (window["num_rows_total"] != count or len(window["rows"]) != ROWS_PER_BIN
            or class_feature["type"]["names"][index] != label):
        raise ValueError(f"Mirror subset changed for {label}")
    result = []
    for row in window["rows"]:
        image = row["row"]["image"]
        source = urlsplit(image["src"])
        expected_path = f"/cached-assets/{REPO}/--/{REVISION}/--/default/train/{row['row_idx']}/image/"
        if (row["row"]["label"] != index or source.scheme != "https" or source.hostname != "datasets-server.huggingface.co"
                or not source.path.startswith(expected_path)):
            raise ValueError("Unexpected image source or label")
        content = fetch(image["src"], limit=5_000_000)
        locator = f"default/train/{row['row_idx']}/image"
        group = f"unverified_ordinal:{label}:{bin_number}"
        photo = Photo("paddy_doctor", locator, f"https://doi.org/{DOI}", target, label, "unassigned", group, "", content)
        inspect(photo)
        if not photo.reason:
            with Image.open(BytesIO(content)) as original:
                exif = original.getexif()
                photo.date = str(exif.get_ifd(34665).get(36867) or exif.get(306) or "").rstrip("\0")
                photo.device = str(exif.get(272) or "").rstrip("\0")
                if photo.date and photo.device:
                    photo.object_id = f"{photo.device}:{photo.date}"
        result.append(photo)
    return result


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "preflight.json"
    if marker.exists():
        raise FileExistsError(marker)
    citation = json_response(f"https://api.datacite.org/dois/{DOI}")["data"]["attributes"]
    rights = [row for row in citation["rightsList"] if row.get("rightsIdentifier") == "cc-by-4.0"]
    if citation["publisher"] != "IEEE DataPort" or len(rights) != 1 or json_response(MIRROR_API)["sha"] != REVISION:
        raise ValueError("The verified licensing or mirror revision changed")
    tasks = [(index, bin_number) for index in LABELS for bin_number in range(BINS)]
    with ThreadPoolExecutor(4) as workers:
        photos = [p for batch in workers.map(load_window, tasks) for p in batch]
    if json_response(MIRROR_API)["sha"] != REVISION or len({p.locator for p in photos}) != len(photos):
        raise ValueError("The mirror revision or sample identifiers changed during acquisition")
    print(f"Screening {len(photos)} traceable sample images", flush=True)
    protected = protection()
    filter_protected(photos, protected)
    deduplicate(photos)
    records = []
    for photo in photos:
        name = photo.sha256 + (photo.extension or ".bin")
        path = output / name
        if path.exists() and file_sha256(path) != photo.sha256:
            raise ValueError(f"Existing sample was modified: {path}")
        if not path.exists():
            path.write_bytes(photo.content)
        records.append({"locator": photo.locator, "source_label": photo.source_label, "class_name": photo.class_name,
                        "screen": photo.reason or "unassigned", "related": photo.related, "ordinal_bin": photo.group,
                        "sha256": photo.sha256, "file": name, "width": photo.width, "height": photo.height,
                        "exif_date": photo.date, "exif_camera": photo.device})
    evidence = {"acquired_utc": datetime.now(timezone.utc).isoformat(), "doi": DOI, "publisher": citation["publisher"],
                "reuse_right": rights[0], "mirror": REPO, "mirror_revision": REVISION,
                "model_inference_run": False, "role": "unassigned", "master_fingerprint": protected[0],
                "visual_radius": DISTANCE, "records": records}
    marker.write_text(json.dumps(evidence, indent=2) + "\n")
    print(dict(Counter((p.source_label, p.reason or "unassigned") for p in photos)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
