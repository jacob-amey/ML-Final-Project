"""Serve the standalone Regional CNN app on the local machine."""

import argparse
from collections import OrderedDict
import hashlib
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from threading import Lock, Thread
from urllib.parse import parse_qs, urlsplit
import webbrowser

from PIL import Image, UnidentifiedImageError
import torch


ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
ARTIFACT = ROOT / "models/regional"
CHECKPOINT_SHA256 = "63ebd4ede4cfbff1aefe7a3a30c8ac1dd8f0d86e6a1d73b1d56feb4ac7acce6c"
MANIFEST_SHA256 = "70d50acd033900b46471a0baf7ff93f04f12b07856a26d502529a9f715507942"
DEFAULT_PORT = 8765
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
CROP_GROUPS = {
    "fruit": {"name": "Fruit & berries", "plants": ["apple", "blueberry", "cherry", "grape", "peach", "strawberry"]},
    "vegetable": {"name": "Vegetables", "plants": ["bell_pepper", "cabbage", "carrot", "cucumber", "onion",
                                                "pea", "potato", "pumpkin", "squash", "tomato", "zucchini"]},
    "field": {"name": "Field crops", "plants": ["bean", "corn", "rice", "rye", "sorghum", "soybean", "wheat"]},
    "tea": {"name": "Tea", "plants": ["tea"]},
}
RUNTIME_FILES = (
    "model.pt", "class_to_idx.json", "preprocessing.json", "config.json",
    "runtime/leafcheck/__init__.py", "runtime/leafcheck/inference.py",
    "runtime/leafcheck/model.py", "runtime/leafcheck/preprocessing.py",
    "runtime/leafcheck/scoring.py",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_model():
    manifest_path = ARTIFACT / "artifact.json"
    if sha256(manifest_path) != MANIFEST_SHA256:
        raise ValueError("The bundled Regional release manifest has changed.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["checkpoint_sha256"] != CHECKPOINT_SHA256:
        raise ValueError("The bundle does not identify the presentation checkpoint.")
    for relative in RUNTIME_FILES:
        if sha256(ARTIFACT / relative) != manifest["files"][relative]:
            raise ValueError(f"Regional bundle checksum failed for {relative}.")
    sys.path.insert(0, str(ARTIFACT / "runtime"))
    from leafcheck.inference import Predictor

    return Predictor(ARTIFACT, device="cpu", load_evaluation=False)


def add_validation_evidence(predictor, validation, evidence):
    metrics = evidence["metrics"]
    policy = evidence["inference_policy"]
    if not (
        evidence["checkpoint_sha256"] == CHECKPOINT_SHA256
        and evidence["dataset_fingerprint"] == predictor.metadata["dataset_fingerprint"]
        and evidence["evaluation_role"] == "development_validation"
        and policy["name"] == predictor.policy["name"]
        and policy["temperature"] == predictor.policy["temperature"]
        and metrics["samples"] == validation["sample_count"]
        and metrics["accuracy"] == validation["accuracy"]
        and metrics["macro_f1"] == validation["macro_f1"]
    ):
        return None
    validation.update({key: metrics[key] for key in ("weighted_f1", "macro_precision", "macro_recall")})
    return evidence["refinement_minutes"]


def read_bundled_classes():
    """Keep the reference pages usable while the checkpoint initializes."""
    manifest_path = ARTIFACT / "artifact.json"
    class_path = ARTIFACT / "class_to_idx.json"
    try:
        if sha256(manifest_path) != MANIFEST_SHA256:
            return []
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if sha256(class_path) != manifest["files"]["class_to_idx.json"]:
            return []
        mapping = json.loads(class_path.read_text(encoding="utf-8"))
        return sorted(mapping, key=mapping.__getitem__)
    except (OSError, ValueError, KeyError, TypeError):
        return []


class RegionalServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, predictor=None):
        self.predictor = None
        self.model_info = None
        self.model_error = False
        self.inference_error = False
        self.model_lock = Lock()
        self.prediction_cache = OrderedDict()
        self.prediction_cache_size = 32
        self.bundled_classes = read_bundled_classes() if predictor is None else predictor.classes
        self.groups = self.crop_groups(self.bundled_classes)
        self.crops = {}
        if predictor is not None:
            self.set_predictor(predictor)
        super().__init__(address, Handler)

    @staticmethod
    def crop_groups(classes):
        plants = {label.partition("__")[0] for label in classes}
        return {
            key: {"name": group["name"], "plants": [plant for plant in group["plants"] if plant in plants]}
            for key, group in CROP_GROUPS.items() if plants.intersection(group["plants"])
        }

    def set_predictor(self, predictor):
        self.groups = self.crop_groups(predictor.classes)
        self.crops = {}
        for label in predictor.classes:
            crop, condition = label.split("__", 1)
            self.crops.setdefault(crop, []).append(condition)
        config = json.loads((ARTIFACT / "config.json").read_text(encoding="utf-8"))
        preprocessing = json.loads((ARTIFACT / "preprocessing.json").read_text(encoding="utf-8"))
        validation = dict(predictor.metadata["deployment_validation"])
        try:
            archived = json.loads((ARTIFACT / "evaluation-clean.json").read_text(encoding="utf-8"))
            refinement_minutes = add_validation_evidence(predictor, validation, archived)
        except (OSError, ValueError, KeyError, TypeError):
            refinement_minutes = None
        self.model_info = {
            "version": predictor.metadata["model_version"],
            "recipe": predictor.artifact["selected"],
            "input_size": predictor.metadata["input_size"],
            "inference_policy": predictor.policy["name"],
            "validation": validation,
            "architecture": config["model"]["architecture"],
            "channels": config["model"]["channels"],
            "parameter_count": sum(parameter.numel() for parameter in predictor.model.parameters()),
            "file_size": (ARTIFACT / "model.pt").stat().st_size,
            "augmentation": config["augmentation"],
            "refinement_epochs": config["max_epochs"],
            "dataset": predictor.metadata["dataset"],
            "training_images": predictor.metadata["train_images"],
            "selected_epoch": predictor.metadata["selected_epoch"],
            "preprocessing": preprocessing["version"],
            "refinement_minutes": refinement_minutes,
            "frozen_utc": predictor.artifact["frozen_utc"],
        }
        self.predictor = predictor

    def initialize_model(self):
        try:
            self.set_predictor(load_model())
            print("Regional CNN loaded.", flush=True)
        except (OSError, ValueError, KeyError, AssertionError, RuntimeError) as error:
            self.model_error = True
            print(f"Regional CNN could not load its bundled model. {error}", file=sys.stderr, flush=True)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def end_headers(self):
        cache_control = "no-store" if urlsplit(getattr(self, "path", "")).path.startswith("/api/") else "no-cache"
        self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob:; object-src 'none'; base-uri 'none'",
        )
        super().end_headers()

    def send_json(self, payload, status=HTTPStatus.OK):
        body = json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # The browser canceled or replaced this upload.

    def do_GET(self):
        request = urlsplit(self.path)
        if request.path == "/api/status":
            predictor = self.server.predictor
            state = "limited" if self.server.model_error or self.server.inference_error else (
                "ready" if predictor is not None else "initializing"
            )
            payload = {"ready": predictor is not None, "state": state}
            if predictor is not None or self.server.bundled_classes:
                payload["checkpoint_sha256"] = CHECKPOINT_SHA256
            if parse_qs(request.query).get("brief") == ["1"]:
                return self.send_json(payload)
            payload["groups"] = self.server.groups
            if predictor is not None:
                payload.update(
                    checkpoint_sha256=CHECKPOINT_SHA256,
                    classes=predictor.classes,
                    crops=self.server.crops,
                    model=self.server.model_info,
                )
            elif self.server.bundled_classes:
                payload.update(checkpoint_sha256=CHECKPOINT_SHA256, classes=self.server.bundled_classes)
            return self.send_json(payload)
        if request.path == "/api/model/checkpoint":
            return self.send_checkpoint()
        return super().do_GET()

    def send_checkpoint(self):
        if self.server.predictor is None:
            return self.send_json({"error": "The model is unavailable."}, HTTPStatus.SERVICE_UNAVAILABLE)
        try:
            body = (ARTIFACT / "model.pt").read_bytes()
        except OSError:
            return self.send_json({"error": "The checkpoint is unavailable."}, HTTPStatus.SERVICE_UNAVAILABLE)
        if hashlib.sha256(body).hexdigest() != CHECKPOINT_SHA256:
            return self.send_json({"error": "The checkpoint could not be verified."}, HTTPStatus.SERVICE_UNAVAILABLE)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Disposition", 'attachment; filename="leafcheck125-regional-v1.pt"')
        self.send_header("Content-Length", str(len(body)))
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        request = urlsplit(self.path)
        if request.path != "/api/predict/regional":
            return self.send_json({"error": "Unknown upload route."}, HTTPStatus.NOT_FOUND)
        if self.server.predictor is None:
            return self.send_json({"error": "The local model is not ready yet."}, HTTPStatus.SERVICE_UNAVAILABLE)
        query = parse_qs(request.query, keep_blank_values=True)
        scope = {}
        for key in ("group", "crop", "condition"):
            values = query.get(key, [])
            if values and (len(values) != 1 or not values[0]):
                return self.send_json({"error": "Choose one value for each filter."}, HTTPStatus.BAD_REQUEST)
            scope[key] = values[0] if values else None

        group, crop, condition = (scope[key] for key in ("group", "crop", "condition"))
        if group is not None and group not in self.server.groups:
            return self.send_json({"error": "Choose a supported crop group."}, HTTPStatus.BAD_REQUEST)
        if crop is not None and crop not in self.server.crops:
            return self.send_json({"error": "Choose a supported plant or use Automatic."}, HTTPStatus.BAD_REQUEST)
        plants = self.server.groups[group]["plants"] if group else self.server.crops
        if crop and crop not in plants:
            return self.send_json({"error": "Choose a plant in the selected crop group."}, HTTPStatus.BAD_REQUEST)
        if crop:
            plants = [crop]
        labels = {f"{plant}__{label}" for plant in plants for label in self.server.crops[plant]
                  if condition is None or condition == label}
        if not labels:
            return self.send_json({"error": "This condition is outside the selected plant or crop group."},
                                  HTTPStatus.BAD_REQUEST)
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.send_json({"error": "Invalid file size."}, HTTPStatus.BAD_REQUEST)
        if not 0 < length <= MAX_BYTES:
            self.close_connection = True
            return self.send_json({"error": "Choose a photo up to 10 MB."}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        try:
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("Incomplete upload")
            digest = hashlib.sha256(raw).digest()
            with self.server.model_lock:
                cached = self.server.prediction_cache.get(digest)
                if cached is not None:
                    self.server.prediction_cache.move_to_end(digest)
                    automatic_label = cached["label"]
                    scores = cached["class_scores"]
                    elapsed_ms = 0.0
                else:
                    buffer = BytesIO(raw)
                    with Image.open(buffer) as source:
                        if source.format not in {"JPEG", "MPO", "PNG"}:
                            return self.send_json({"error": "Choose a JPEG or PNG photo."}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                        if source.width * source.height > MAX_PIXELS:
                            raise Image.DecompressionBombError("Photo exceeds the pixel limit")
                    buffer.seek(0)
                    try:
                        result = self.server.predictor.predict(buffer)
                    except RuntimeError:
                        self.server.inference_error = True
                        return self.send_json(
                            {"error": "The model could not process this photo. Try again."},
                            HTTPStatus.SERVICE_UNAVAILABLE,
                        )
                    self.server.inference_error = False
                    automatic_label = result["label"]
                    scores = result["class_scores"]
                    elapsed_ms = result["elapsed_ms"]
                    self.server.prediction_cache[digest] = {
                        "label": automatic_label,
                        "class_scores": scores,
                    }
                    if len(self.server.prediction_cache) > self.server.prediction_cache_size:
                        self.server.prediction_cache.popitem(last=False)
        except Image.DecompressionBombError:
            return self.send_json({"error": "Choose a photo up to 25 megapixels."}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
            return self.send_json({"error": "This photo could not be read. Try another JPEG or PNG."}, HTTPStatus.BAD_REQUEST)
        ranking = sorted(((label, score) for label, score in scores.items() if label in labels),
                         key=lambda item: -item[1])
        return self.send_json({
            **scope,
            "automatic_label": automatic_label,
            "ranking": [{"label": label, "score": score} for label, score in ranking],
            "class_scores": scores,
            "elapsed_ms": elapsed_ms,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Local port (default {DEFAULT_PORT}), or 0 for a temporary port.")
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    threads = int(os.environ.get("LEAFCHECK_THREADS", min(4, os.cpu_count() or 1)))
    torch.set_num_threads(max(1, threads))
    try:
        server = RegionalServer(("127.0.0.1", args.port))
    except OSError as error:
        parser.exit(1, f"Could not open the local server. Try --port 0. {error}\n")
    with server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Open LeafCheck Regional: {url}", flush=True)
        Thread(target=server.initialize_model, daemon=True).start()
        print("Keep this window open. Press Control-C to stop.", flush=True)
        if args.open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nRegional Web App stopped.")


if __name__ == "__main__":
    main()
