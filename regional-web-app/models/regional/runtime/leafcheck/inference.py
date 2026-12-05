"""Small inference runtime; requires only torch and Pillow, never training data."""

import hashlib
import json
from pathlib import Path
import time
import torch
from .model import LeafCNN
from .preprocessing import image_tensor
from .scoring import PredictionScores


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Predictor:
    def __init__(self, artifact, device="cpu", load_evaluation=True):
        artifact = Path(artifact)
        self.directory = artifact if artifact.is_dir() else artifact.parent
        self.path = artifact / "model.pt" if artifact.is_dir() else artifact
        manifest_path = self.directory / "artifact.json"
        self.artifact = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        if self.artifact:
            assert file_hash(self.path) == self.artifact["checkpoint_sha256"], "Model artifact fingerprint mismatch"
        checkpoint = torch.load(self.path, map_location="cpu", weights_only=True)
        version = checkpoint["model_version"]
        expected_classes = {"leafcheck177-v1": 177, "leafcheck125-regional-v1": 125}[version]
        self.classes = checkpoint["classes"]; self.spec = checkpoint["preprocessing"]
        assert len(self.classes) == len(set(self.classes)) == expected_classes
        assert checkpoint["class_to_idx"] == {name: i for i, name in enumerate(self.classes)}
        for name, expected in [("class_to_idx.json", checkpoint["class_to_idx"]), ("preprocessing.json", self.spec),
                               ("config.json", checkpoint["config"])]:
            path = self.directory / name
            if path.exists():
                assert json.loads(path.read_text()) == expected, f"Inconsistent artifact metadata: {name}"
        self.device = torch.device(device)
        self.model = LeafCNN(**checkpoint["model_config"]).to(device=self.device, dtype=torch.float32, memory_format=torch.channels_last)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True); self.model.eval()
        self.policy = self.artifact.get("inference_policy", {"name": "single_view"})
        self.scoring_model = PredictionScores(self.model, self.policy).to(self.device).eval()
        dataset = checkpoint.get("dataset", {"version": "leafcheck177_final-v1",
                                             "split_counts": {"train": 59008, "val": 16836, "test": 8425}})
        split_counts = dataset["split_counts"]
        self.metadata = {"name": "Final Custom CNN" if expected_classes == 177 else "Regional Custom CNN",
                         "ready": True, "class_count": expected_classes, "classes": self.classes,
                         "model_version": version, "dataset": dataset["version"],
                         "dataset_fingerprint": checkpoint["dataset_fingerprint"],
                         "parameters": checkpoint["parameters"], "input_size": self.spec["input_size"],
                         "selected_epoch": checkpoint["epoch"], "train_images": split_counts["train"],
                         "validation_images": split_counts["val"],
                         "preprocessing": self.spec, "selection": checkpoint["selection"],
                         "validation": checkpoint["validation"], "checkpoint_sha256": file_hash(self.path),
                         "inference_policy": self.policy["name"],
                         "deployment_validation": self.artifact.get("deployment_validation", checkpoint["validation"]),
                         "comparison_note": "Earlier pilots have different label spaces/splits. Create ML's declared training/validation data overlaps this new holdout. The frozen Compact177 full-data reference and training-frequency rule share the final held-out protocol.",
                         "limitations": "Source annotations; rare classes; missing specimen IDs; unknown-input and field-photo performance not guaranteed."}
        if expected_classes != 177:
            self.metadata["comparison_note"] = "Regional 125-class validation and test use a separate release and class map."
        if not load_evaluation:
            return
        evaluation = self.directory / "test_metrics.json"
        if evaluation.exists():
            self.metadata["test"] = json.loads(evaluation.read_text()); self.metadata["test_images"] = split_counts["test"]
        baseline = self.directory / "baseline_metrics.json"
        if baseline.exists(): self.metadata["baseline"] = json.loads(baseline.read_text())
        external = self.directory / "external_metrics.json"
        if external.exists(): self.metadata["external"] = json.loads(external.read_text())
        reference = self.directory / "reference/test_metrics.json"
        if reference.exists(): self.metadata["reference"] = json.loads(reference.read_text())

    @torch.inference_mode()
    def logits(self, path):
        return self.scoring_model(image_tensor(path, self.spec, self.device)).cpu()

    @torch.inference_mode()
    def predict(self, path):
        start = time.perf_counter()
        probabilities = self.logits(path).softmax(1)[0].tolist()
        index = max(range(len(self.classes)), key=probabilities.__getitem__)
        interpretation = ("Model score temperature-scaled on regional validation. Treat it as a ranking across supported classes."
                          if self.policy.get("temperature", 1.0) != 1.0 else
                          "Uncalibrated model score. Treat it as a ranking across supported classes.")
        return {"label": self.classes[index], "score": probabilities[index],
                "class_scores": dict(zip(self.classes, probabilities)),
                "elapsed_ms": (time.perf_counter() - start) * 1000,
                "model_version": self.metadata["model_version"],
                "score_interpretation": interpretation}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True); parser.add_argument("image", type=Path)
    args = parser.parse_args(); torch.set_num_threads(4)
    result = Predictor(args.artifact).predict(args.image)
    result["top_five"] = sorted(result.pop("class_scores").items(), key=lambda item: -item[1])[:5]
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
