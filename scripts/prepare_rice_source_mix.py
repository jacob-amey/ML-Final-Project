"""Replace a fixed subset of the Paddy Doctor brown-spot training rows."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from prepare_blight_dataset import DISTANCE, ROOT, Photo, deduplicate, inspect
from prepare_final_dataset import file_sha256


PADDY = "f7ae0479e422d4fc5832641ffe73a10b006c41036c0366ac10ffce52bb0d8378"
MUNNA = "42da855e02efe933e813569c233712d84d3d09507a455ebc4d841441e4b559b3"
VALIDATION = "cca7362d5f9f284c00431f9b28ce4918e46974f7893f92fa8fc57f5eaa527de1"
BROWN = "rice__brown_spot"
HEALTHY = "rice__healthy"
OUTPUT = ROOT / "data/processed/leafcheck_rice_source_mix_v1"


def registry(filename, expected):
    path = ROOT / "data/manifests" / filename
    if file_sha256(path) != expected:
        raise ValueError(f"Changed registry: {path}")
    return json.loads(path.read_text())


def source_archive(record):
    path = ROOT / record["archive"]["path"]
    if file_sha256(path) != record["archive"]["sha256"]:
        raise ValueError(f"Changed source archive: {path}")
    return ZipFile(path)


def build(output=OUTPUT):
    if output.exists():
        raise FileExistsError(output)
    paddy = registry("leafcheck_paddy_doctor_training_v1.json", PADDY)
    munna = registry("leafcheck_rice_field_training_v1.json", MUNNA)
    validation = registry("leafcheck_rice_field_validation_v1.json", VALIDATION)
    if len({r["base_fingerprint"] for r in (paddy, munna, validation)}) != 1:
        raise ValueError("Input registries use different master releases")
    if any(r["source_split"] != "train" or r["role"] != "experimental training only" for r in (paddy, munna)):
        raise ValueError("Input archives must both be training-only")
    cohorts = defaultdict(list)
    for i, row in enumerate(paddy["members"]):
        if row["class_name"] == BROWN:
            cohorts[row["group"]].append(i)
    if len(cohorts) != 20 or {len(indices) for indices in cohorts.values()} != {20}:
        raise ValueError("Changed Paddy Doctor ordinal coverage")
    slots = []
    for ordinal, name in enumerate(sorted(cohorts)):
        ordered = sorted(cohorts[name], key=lambda i: paddy["members"][i]["sha256"])
        slots.extend(ordered[:7 if ordinal % 4 == 0 else 6])
    brown_rows = sorted((r for r in munna["members"] if r["class_name"] == BROWN), key=lambda r: r["sha256"])
    if len(brown_rows) != 125:
        raise ValueError("Changed Munna brown-spot support")
    replacements = dict(zip(sorted(slots), brown_rows, strict=True))
    original = paddy["members"]
    rows = [dict(replacements.get(i, row), source="munna" if i in replacements else "paddy_doctor")
            for i, row in enumerate(original)]
    if ([r["class_name"] for r in rows] != [r["class_name"] for r in original]
            or Counter(r["class_name"] for r in rows) != {BROWN: 400, HEALTHY: 400}
            or len({r["sha256"] for r in rows}) != 800
            or {r["sha256"] for r in rows} & {r["sha256"] for r in validation["records"]}):
        raise ValueError("Changed label exposure or overlapping image membership")
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "release"
        staged.mkdir()
        photos = []
        with (source_archive(paddy) as first, source_archive(munna) as second,
              ZipFile(staged / "training.zip", "w") as dest):
            for row in rows:
                name = row["member"]
                content = (second if row["source"] == "munna" else first).read(name)
                if sha256(content).hexdigest() != row["sha256"]:
                    raise ValueError(f"Changed original image {name}")
                photo = Photo(row["source"], row["source_locator"], "", row["class_name"],
                              row["class_name"], "train", row["group"], "", content)
                inspect(photo)
                photos.append(photo)
                dest.writestr(ZipInfo(name), content)
        deduplicate(photos)
        flagged = [photo.locator for photo in photos if photo.reason]
        if flagged:
            raise ValueError(f"Combined training set contains a flagged image: {flagged[:5]}")
        record = {
            "base_fingerprint": paddy["base_fingerprint"],
            "source_split": "train",
            "role": "experimental training only",
            "source": "Paddy Doctor via Project-AgML and Munna RiceLeafDiseaseBD v3, both CC BY 4.0",
            "class_names": paddy["class_names"],
            "archive": {"path": str((output / "training.zip").relative_to(ROOT)),
                        "sha256": file_sha256(staged / "training.zip")},
            "source_manifest_sha256": {"paddy_doctor": PADDY, "munna": MUNNA},
            "validation_manifest_sha256": VALIDATION,
            "members": rows,
        }
        (staged / "train.json").write_text(json.dumps(record, indent=2) + "\n")
        audit = {
            "archive_sha256": record["archive"]["sha256"],
            "manifest_sha256": file_sha256(staged / "train.json"),
            "same_class_order": True,
            "brown_spot_sources": dict(Counter(r["source"] for r in rows if r["class_name"] == BROWN)),
            "removed_by_ordinal_group": dict(Counter(original[i]["group"] for i in slots)),
            "source_archives_verified": True,
            "combined_training_originals_verified": len(photos),
            "combined_exact_pixel_or_perceptual_flags": len(flagged),
            "perceptual_distance": DISTANCE,
            "field_validation_count": len(validation["records"]),
            "field_raw_overlap": 0,
        }
        (staged / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        staged.rename(output)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    build()
