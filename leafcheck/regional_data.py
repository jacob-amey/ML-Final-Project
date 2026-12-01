"""Versioned regional release and isolated development pixel caches."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from .common import atomic_json, sha256
from .data import PixelCache, build_cache, split_rows, training_statistics
from .preprocessing import PREPROCESSING_VERSION


def release(root):
    root = Path(root).resolve()
    info = json.loads((root / "release.json").read_text())
    hashes = {name: sha256(root / name) for name in info["files_sha256"]}
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    if hashes != info["files_sha256"] or fingerprint != info["fingerprint"]:
        raise ValueError("Regional dataset metadata failed its release fingerprint")
    mapping = json.loads((root / "class_to_idx.json").read_text())
    classes = sorted(mapping, key=mapping.get)
    if len(classes) != 125 or [mapping[name] for name in classes] != list(range(len(classes))):
        raise ValueError("Expected a 125-class regional release with consecutive indices")
    groups = defaultdict(set)
    seen = {key: set() for key in ("image_id", "sha256", "pixel_d4_sha256", "output_relative_path")}
    split_counts = {}
    for split in ("train", "val", "test"):
        rows = split_rows(split, root)
        if set(Counter(row["class_name"] for row in rows)) != set(classes):
            raise ValueError(f"Incomplete class coverage for {split}")
        split_counts[split] = len(rows)
        for row in rows:
            path = Path(row["output_relative_path"])
            if path.parts[:2] != (split, row["class_name"]) or len(path.parts) != 3:
                raise ValueError(f"Unsafe or inconsistent image path: {path}")
            if int(row["class_id"]) != mapping[row["class_name"]] or not row["group_id"]:
                raise ValueError(f"Inconsistent label or group: {path}")
            for key, values in seen.items():
                value = row[key]
                if not value or value in values:
                    raise ValueError(f"Missing or repeated {key}: {path}")
                values.add(value)
            groups[row["group_id"]].add(split)
    if split_counts != info["split_counts"] or any(len(splits) != 1 for splits in groups.values()):
        raise ValueError("Split counts or group assignments differ")
    return {"version": info["version"], "root": str(root), "fingerprint": fingerprint,
            "split_counts": split_counts, "classes": classes, "class_to_idx": mapping,
            "recorded_groups": len(groups), "release_files": hashes}


def directory(cache_root, frozen, size):
    return Path(cache_root) / frozen["fingerprint"] / f"{PREPROCESSING_VERSION}_{size}"


def prepare(frozen, cache_root, size, workers=6):
    target = directory(cache_root, frozen, size)
    for split in ("train", "val"):
        build_cache(split, size, frozen, workers, directory=target)
    spec_path = target / "preprocessing.json"
    if not spec_path.exists():
        train = PixelCache("train", size, frozen, directory=target)
        spec = training_statistics(train)
        atomic_json(spec_path, {**spec, "statistics_fingerprint": frozen["fingerprint"]})
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    prepare(release(args.dataset), args.cache, args.size, args.workers)
