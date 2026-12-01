"""A CPU-only release fixture exercises the regional train, freeze and runtime contract."""

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from leafcheck.common import sha256
from leafcheck.regional_data import directory, prepare, release
from leafcheck.regional_evaluate import finalize
from leafcheck.train import train


class RegionalPipelineTest(unittest.TestCase):
    def test_resume_freeze_evaluate_and_independently_predict(self):
        with tempfile.TemporaryDirectory(prefix="regional-release-fixture-") as work:
            base = Path(work)
            root, study = base / "data", base / "study"
            study.mkdir()
            mapping = {f"fixture__{i:03d}": i for i in range(125)}
            rng = np.random.default_rng(1)
            rows = []
            for split in ("train", "val", "test"):
                for name, index in mapping.items():
                    path = root / split / name / "fixture.jpg"
                    path.parent.mkdir(parents=True)
                    Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(path)
                    digest = sha256(path)
                    rows.append({"image_id": digest, "sha256": digest, "pixel_d4_sha256": digest,
                                 "output_relative_path": str(path.relative_to(root)), "group_id": digest,
                                 "class_name": name, "class_id": index, "split": split, "status": "included",
                                 "source": "synthetic fixture", "membership_origin": "fixture"})
            (root / "class_to_idx.json").write_text(json.dumps(mapping))
            with (root / "manifest.csv").open("w") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            hashes = {name: sha256(root / name) for name in ("class_to_idx.json", "manifest.csv")}
            fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
            (root / "release.json").write_text(json.dumps({"version": "synthetic fixture", "fingerprint": fingerprint,
                "files_sha256": hashes, "split_counts": {split: 125 for split in ("train", "val", "test")}}))
            (study / "benchmark.json").write_text(json.dumps({"hardware": {"cpu": "CPU fixture"}}))
            frozen = release(root)
            prepare(frozen, study / "cache", 64, 2)
            test_cache = directory(study / "cache", frozen, 64) / "test.npy"
            config = {
                "device": "cpu", "seed": 434, "input_size": 64, "model": {"architecture": "residual_v1", "num_classes": 125},
                "regional_dataset": {"root": str(root), "cache_root": str(study / "cache"), "fingerprint": fingerprint},
                "batch_size": 32, "validation_batch_size": 32, "learning_rate": .002, "weight_decay": .0001,
                "augmentation": "dihedral", "max_epochs": 1, "min_epochs": 1, "patience": 2, "class_weight_power": .5,
                "hypothesis": "Synthetic software verification only.",
            }
            run = study / "experiments/v2-baseline"
            train(config, run, max_updates=1)
            train(config, run, resume=True)
            self.assertFalse(test_cache.exists())
            with patch("leafcheck.regional_evaluate.device_for", return_value=torch.device("cpu")):
                finalize(study, frozen, run)
                receipt = sha256(study / "final/test_receipt.json")
                finalize(study, frozen)
                self.assertEqual(receipt, sha256(study / "final/test_receipt.json"))
            completion = json.loads((study / "final/completion.json").read_text())
            self.assertEqual(completion["dataset_fingerprint"], fingerprint)
            self.assertIn(completion["independent_cli_prediction"]["label"], mapping)
            self.assertTrue((study / "reports/figures/test_confusion_matrix.png").is_file())
