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
from threading import Lock
from urllib.parse import parse_qs, urlsplit
import webbrowser

from PIL import Image, UnidentifiedImageError
import torch


ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
ARTIFACT = ROOT / "models/regional"
CHECKPOINT_SHA256 = "63ebd4ede4cfbff1aefe7a3a30c8ac1dd8f0d86e6a1d73b1d56feb4ac7acce6c"
MANIFEST_SHA256 = "70d50acd033900b46471a0baf7ff93f04f12b07856a26d502529a9f715507942"
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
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


class RegionalServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, predictor):
        self.predictor = predictor
        self.model_lock = Lock()
        self.prediction_cache = OrderedDict()
        self.prediction_cache_size = 32
        self.crops = {}
        for label in predictor.classes:
            crop, condition = label.split("__", 1)
            self.crops.setdefault(crop, []).append(condition)
        super().__init__(address, Handler)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def end_headers(self):
        cache_control = "no-store" if urlsplit(getattr(self, "path", "")).path.startswith("/api/") else "public, max-age=300"
        self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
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
        if urlsplit(self.path).path == "/api/status":
            predictor = self.server.predictor
            return self.send_json({
                "ready": True,
                "checkpoint_sha256": CHECKPOINT_SHA256,
                "classes": self.server.predictor.classes,
                "crops": self.server.crops,
                "model": {
                    "version": predictor.metadata["model_version"],
                    "recipe": predictor.artifact["selected"],
                    "input_size": predictor.metadata["input_size"],
                    "inference_policy": predictor.policy["name"],
                    "validation": predictor.metadata["deployment_validation"],
                },
            })
        return super().do_GET()

    def do_POST(self):
        request = urlsplit(self.path)
        if request.path != "/api/predict/regional":
            return self.send_json({"error": "Unknown upload route."}, HTTPStatus.NOT_FOUND)
        crop_values = parse_qs(request.query, keep_blank_values=True).get("crop", [])
        if crop_values and (len(crop_values) != 1 or crop_values[0] not in self.server.crops):
            return self.send_json({"error": "Choose a supported plant or use Automatic."}, HTTPStatus.BAD_REQUEST)
        crop = crop_values[0] if crop_values else None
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
                    result = self.server.predictor.predict(buffer)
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
        eligible = scores if crop is None else {label: score for label, score in scores.items()
                                                if label.split("__", 1)[0] == crop}
        ranking = sorted(eligible.items(), key=lambda item: -item[1])
        return self.send_json({
            "crop": crop,
            "automatic_label": automatic_label,
            "ranking": [{"label": label, "score": score} for label, score in ranking],
            "class_scores": scores,
            "elapsed_ms": elapsed_ms,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0, help="Local port, or 0 for a free port.")
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    threads = int(os.environ.get("LEAFCHECK_THREADS", min(4, os.cpu_count() or 1)))
    torch.set_num_threads(max(1, threads))
    try:
        predictor = load_model()
    except (OSError, ValueError, KeyError, AssertionError, RuntimeError) as error:
        parser.exit(1, f"Regional CNN could not load its bundled model. {error}\n")
    try:
        server = RegionalServer(("127.0.0.1", args.port), predictor)
    except OSError as error:
        parser.exit(1, f"Could not open the local server. Try --port 0. {error}\n")
    with server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Regional Web App is ready: {url}", flush=True)
        print("Keep this window open. Press Control-C to stop.", flush=True)
        if args.open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nRegional Web App stopped.")


if __name__ == "__main__":
    main()
