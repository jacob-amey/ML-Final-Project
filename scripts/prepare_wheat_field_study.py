"""Pin the screened wheat training addition and the source-held pilot protocol."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from prepare_final_dataset import file_sha256, read_csv
from prepare_long_wheat_training import DEFAULT, LABELS, NUST, ROOT


MANIFEST = ROOT / "data/manifests/leafcheck_wheat_field_training_v1.json"
PLAN = ROOT / "configs/leafcheck_wheat_field_study_v1.json"
RICE_VALIDATION = ROOT / "data/manifests/leafcheck_rice_field_validation_v1.json"
ARCHIVE = ROOT / "data/processed/leafcheck_wheat_field_study_v1/training.zip"
ARMS = ("matched_repeat", "new_field")


def relative(path):
    return str(path.relative_to(ROOT))


def reference(path):
    return {"path": relative(path), "sha256": file_sha256(path)}


def create(path, value):
    if path.is_file():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Registered study file differs: {path}")
        return
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def prepare():
    base = json.loads((ROOT / "data/manifests/leafcheck177_frozen.json").read_text())
    release_path = DEFAULT / "release.json"
    release = json.loads(release_path.read_text())
    if (release["base_release"] != base["fingerprint"] or set(release["train_only_counts"]) != set(LABELS.values())
            or min(release["train_only_counts"].values()) < 90
            or any(file_sha256(DEFAULT / name) != digest for name, digest in release["files_sha256"].items())):
        raise ValueError("The wheat release is incomplete or has insufficient cleared support")
    configs = {arm: ROOT / f"configs/leafcheck_wheat_field_{arm}_seed434.json" for arm in ARMS}
    rows = sorted((row for row in read_csv(DEFAULT / "manifest.csv") if row["status"] == "included"),
                  key=lambda row: row["sha256"])
    validation = json.loads(NUST.read_text())["records"] + json.loads(RICE_VALIDATION.read_text())["records"]
    train_ids = {row["sha256"] for row in rows}
    if (train_ids.intersection(row["sha256"] for row in validation) or len(train_ids) != len(rows)
            or len(rows) != sum(release["train_only_counts"].values()) or any(row["split"] != "train" for row in rows)):
        raise ValueError("Inconsistent split membership")
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    members = []
    with TemporaryDirectory(dir=ARCHIVE.parent) as scratch:
        temporary = Path(scratch) / "training.zip"
        with ZipFile(temporary, "w") as archive:
            for row in rows:
                path = DEFAULT / row["output_relative_path"]
                if file_sha256(path) != row["sha256"]:
                    raise ValueError(f"Changed original {row['source_locator']}")
                archive.writestr(ZipInfo(row["output_relative_path"]), path.read_bytes())
                members.append({"member": row["output_relative_path"], "class_name": row["class_name"],
                                "sha256": row["sha256"], "source_locator": row["source_locator"], "group": row["group_id"]})
        digest = file_sha256(temporary)
        if MANIFEST.is_file() and json.loads(MANIFEST.read_text())["archive"]["sha256"] != digest:
            raise ValueError("Rebuilt archive differs from the registered training manifest")
        if ARCHIVE.is_file():
            if file_sha256(ARCHIVE) != digest:
                raise ValueError("Existing archive differs from the verified source images")
        else:
            temporary.rename(ARCHIVE)
    create(MANIFEST, {"base_fingerprint": base["fingerprint"], "role": "experimental training only",
                      "source_split": "train", "source": "Long et al. Wheat Disease Dataset Small, CC BY 4.0",
                      "source_fingerprint": release["fingerprint"], "class_names": sorted(LABELS.values()),
                      "archive": reference(ARCHIVE), "members": members})
    recipe = json.loads((ROOT / "configs/leafcheck_rice_field_matched_repeat_seed434.json").read_text())
    for arm, path in configs.items():
        create(path, {**recipe, "experiment": f"wheat-field-{arm}-seed434", "reference": "Matched wheat field study v1",
                      "hypothesis": "Field acquisition variety improves stripe-rust retrieval across collections.",
                      "training_addition": {"arm": arm, "manifest": relative(MANIFEST),
                                            "sha256": file_sha256(MANIFEST)}})
    create(PLAN, {"hypothesis": "Field acquisition variety improves stripe-rust retrieval in the NUST collection beyond matching the same label frequency.",
                  "seed": recipe["seed"], "epochs": recipe["max_epochs"], "input_size": recipe["input_size"],
                  "configs": {arm: relative(path) for arm, path in configs.items()},
                  "training": reference(MANIFEST), "validation": reference(NUST), "rice_guard": reference(RICE_VALIDATION),
                  "source_counts": release["train_only_counts"], "reference_sha256": "3fa7e014945736b036f85aab1d0af06eafa27a7193a406c9c6349b4a133f23a8",
                  "selection": "Full 177-label master validation macro-F1, lower validation loss within 1e-6, then earlier epoch. Re-score the chosen epochs with eight-view probabilities.",
                  "advance": {"min_master_macro_f1_delta": -0.005, "min_master_accuracy_delta": -0.005,
                              "min_master_wheat_macro_f1_delta": -0.010, "min_target_count_gain": 4,
                              "min_target_count_vs_deployed": 3, "max_wrong_crop_increase": 0,
                              "max_loss_per_supported_date": 1, "min_rice_mean_f1_delta": -0.025},
                  "decision": "A promising result requires every guard before paired seed replication. A positive-mask, single-source diagnostic is insufficient for deployment. Existing course and publisher test sets stay sealed."})
    print(f"Verified {len(rows)} registered training additions in {relative(PLAN)}", flush=True)


if __name__ == "__main__":
    prepare()
