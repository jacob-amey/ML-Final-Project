"""Local HTTP server using Python's standard library, without a web framework."""

from __future__ import annotations

import argparse
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
from urllib.error import URLError
from urllib.parse import parse_qs, unquote, urlsplit
from urllib.request import urlopen
import warnings
import webbrowser

from PIL import Image, ImageOps, UnidentifiedImageError
import torch
from models import DEMO_ROOT, ModelComparison

WEB_ROOT = (DEMO_ROOT / "web").resolve()
APP_ID = "leafcheck-local-" + hashlib.sha256(str(DEMO_ROOT).encode()).hexdigest()[:12]
revision_files = sorted((DEMO_ROOT / "backend").glob("*.py"))
revision_files.extend(path for path in [
    DEMO_ROOT / "backend/reliability_policy.json", WEB_ROOT / "app.js", WEB_ROOT / "index.html", WEB_ROOT / "styles.css",
] if path.is_file())
reference_file = DEMO_ROOT / "models/final_model.json"
if reference_file.exists():
    revision_files.append(reference_file)
field_study = os.environ.get("LEAFCHECK_FIELD_STUDY", "")
if field_study:
    bundle_file = Path(field_study).expanduser() / "bundle.json"
    if bundle_file.is_file():
        revision_files.append(bundle_file)
regional_study = os.environ.get("LEAFCHECK_REGIONAL_ARTIFACT", "")
if regional_study:
    manifest_file = Path(regional_study).expanduser() / "artifact.json"
    if manifest_file.is_file():
        revision_files.append(manifest_file)
APP_REVISION = hashlib.sha256(b"".join(path.read_bytes() for path in revision_files)
                              + field_study.encode() + regional_study.encode()).hexdigest()[:16]
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000
PIXEL_LIMIT_MESSAGE = "Choose an image at 25 megapixels or less."
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


def main():
    parser = argparse.ArgumentParser(description="Run LeafCheck on this Mac.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--regional-only", action="store_true", help="Start only the pinned Regional CNN.")
    parser.add_argument("--regional-checkpoint-sha256", help="Expected weights hash for an explicitly supplied Regional artifact.")
    args = parser.parse_args()
    regional_artifact = None
    regional_sha256 = args.regional_checkpoint_sha256
    revision = APP_REVISION
    if args.regional_only:
        regional_artifact = regional_study or DEMO_ROOT / "models/regional"
        if not regional_study and not regional_sha256:
            try:
                regional_sha256 = json.loads((DEMO_ROOT / "models/regional_model.json").read_text())["checkpoint_sha256"]
            except (OSError, ValueError, KeyError):
                parser.error("Provide a Regional bundle or set LEAFCHECK_REGIONAL_ARTIFACT and --regional-checkpoint-sha256.")
        if not isinstance(regional_sha256, str) or len(regional_sha256) != 64 or any(c not in "0123456789abcdef" for c in regional_sha256):
            parser.error("--regional-checkpoint-sha256 must identify the expected Regional weights.")
        artifact_manifest = Path(regional_artifact).expanduser() / "artifact.json"
        manifest_bytes = artifact_manifest.read_bytes() if artifact_manifest.is_file() else b""
        revision = hashlib.sha256(APP_REVISION.encode() + b"regional-only" + regional_sha256.encode() + manifest_bytes).hexdigest()[:16]
        torch.set_num_threads(4)
    elif regional_sha256:
        parser.error("--regional-checkpoint-sha256 requires --regional-only.")
    comparison = None

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *handler_args, **kwargs):
            super().__init__(*handler_args, directory=str(WEB_ROOT), **kwargs)

        def end_headers(self):
            # Browser assets and requests stay with this local app.
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; "
                             "style-src 'self'; script-src 'self'; connect-src 'self'; "
                             "font-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            super().end_headers()

        def send_json(self, data, status=200):
            body = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if urlsplit(self.path).path == "/api/status":
                return self.send_json({"app_id": APP_ID, "app_revision": revision, "mode": "live",
                                       "regional_only": args.regional_only, "models": comparison.metadata})
            requested = unquote(urlsplit(self.path).path)
            target = (WEB_ROOT / requested.lstrip("/")).resolve()
            if not target.is_relative_to(WEB_ROOT) or any(p.startswith(".") for p in Path(requested).parts):
                return self.send_error(404)
            if target.is_dir() and not (target / "index.html").exists():
                return self.send_error(404)
            return super().do_GET()

        def do_POST(self):
            request = urlsplit(self.path)
            regional = request.path == "/api/predict/regional"
            if args.regional_only and not regional:
                return self.send_json({"error": "Use the Regional CNN upload endpoint."}, 404)
            if request.path != "/api/predict" and not regional:
                return self.send_json({"error": "Unknown endpoint."}, 404)
            query = parse_qs(request.query, keep_blank_values=True)
            crop_values = [] if regional else query.get("crop", [])
            if crop_values and crop_values != ["potato"]:
                return self.send_json({"error": "Crop context must be potato, or omitted for automatic mode."}, 400)
            regional_values = query.get("crop" if regional else "regional_crop", [])
            regional_model = comparison.adapters.get("regional125")
            if (regional or regional_values) and regional_model is None:
                return self.send_json({"error": "The Regional CNN is unavailable. Check its model bundle and restart LeafCheck."}, 503)
            if regional_values and (len(regional_values) != 1 or regional_values[0] not in regional_model.crop_classes):
                return self.send_json({"error": "Choose one supported Regional crop, or use automatic mode."}, 400)
            crop = crop_values[0] if crop_values else None
            regional_crop = regional_values[0] if regional_values else None
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self.send_json({"error": "Invalid upload size."}, 400)
            if length < 1 or length > MAX_BYTES:
                self.close_connection = True
                return self.send_json({"error": "Choose a JPEG or PNG image under 10 MB."}, 413)
            try:
                raw = self.rfile.read(length)
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(BytesIO(raw)) as source:
                        if source.format not in {"JPEG", "MPO", "PNG"}:
                            return self.send_json({"error": "Choose a JPEG or PNG image."}, 415)
                        if source.width * source.height > MAX_PIXELS:
                            return self.send_json({"error": PIXEL_LIMIT_MESSAGE}, 413)
                        if regional:
                            # The frozen Regional CNN runtime decodes the original bytes and applies its own
                            # EXIF and RGB preprocessing. This avoids lossless staging and other models.
                            result = regional_model.predict(BytesIO(raw), crop=regional_crop)
                            return self.send_json({"source": "live", "models": {"regional125": result}})
                        source.seek(0)
                        source.load()
                        image = ImageOps.exif_transpose(source).convert("RGB")
                with tempfile.TemporaryDirectory(prefix="leafcheck-") as folder:
                    path = Path(folder) / "upload.png"
                    # The temporary lossless PNG preserves the RGB pixels for every model.
                    image.save(path, compress_level=0)
                    result = comparison.predict(path, crop=crop, regional_crop=regional_crop)
                return self.send_json(result)
            except (Image.DecompressionBombError, Image.DecompressionBombWarning):
                return self.send_json({"error": PIXEL_LIMIT_MESSAGE}, 413)
            except (UnidentifiedImageError, OSError, ValueError):
                return self.send_json({"error": "This image could not be read. Try another JPEG or PNG photo."}, 400)

    # A second launch can reopen the app without loading another set of models.
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        if args.open_browser:
            try:
                with urlopen(f"http://127.0.0.1:{args.port}/api/status", timeout=2) as response:
                    existing = json.load(response)
                if existing.get("app_id") == APP_ID and existing.get("app_revision") == revision:
                    webbrowser.open(f"http://127.0.0.1:{args.port}")
                    print("LeafCheck is already running. Opened it in your browser.", flush=True)
                    return
                if existing.get("app_id") == APP_ID:
                    raise SystemExit("An earlier LeafCheck version is still running. Stop its launcher with Control-C, then launch again to load the updated model.")
            except (OSError, URLError, ValueError):
                pass
        raise SystemExit(f"Port {args.port} is already in use. Close the other local app or choose --port 8766.")

    server.daemon_threads = True
    try:
        print("Loading your saved LeafCheck models…", flush=True)
        comparison = ModelComparison(args.regional_only, regional_artifact, regional_sha256)
        local_url = f"http://127.0.0.1:{server.server_port}"
        print(f"LeafCheck is ready: {local_url}", flush=True)
        print("Leave this window open. Press Control-C to stop LeafCheck.", flush=True)
        if args.open_browser:
            webbrowser.open(local_url)
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nLeafCheck stopped.", flush=True)
    finally:
        server.server_close()
        if comparison is not None:
            comparison.close()


if __name__ == "__main__":
    main()
