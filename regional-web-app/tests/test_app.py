"""Check the real HTTP server with the bundled inference runtime."""

from http import HTTPStatus
from http.client import HTTPResponse
from io import BytesIO
import json
import os
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image
import torch

import server


FIXTURES = server.ROOT / "demo-fixtures"
MEMORY_TRANSPORT = os.environ.get("LEAFCHECK_TEST_TRANSPORT") == "memory"


class BufferedConnection:
    """Run the real handler against an HTTP request when loopback binding is unavailable."""

    def __init__(self, request):
        self.request = request
        self.response = BytesIO()

    def makefile(self, mode, *_):
        return BytesIO(self.request)

    def sendall(self, data):
        self.response.write(data)


def buffered_request(httpd, path, data=None):
    method = "GET" if data is None else "POST"
    headers = f"Content-Length: {len(data)}\r\n" if data is not None else ""
    raw = f"{method} {path} HTTP/1.0\r\nHost: localhost\r\n{headers}\r\n".encode()
    connection = BufferedConnection(raw + (data or b""))
    server.Handler(connection, ("127.0.0.1", 12345), httpd)
    response = HTTPResponse(SimpleNamespace(makefile=lambda *_: BytesIO(connection.response.getvalue())))
    response.begin()
    return response


def start_test_server(predictor):
    if MEMORY_TRANSPORT:
        with patch.object(server.RegionalServer, "server_bind"), patch.object(server.RegionalServer, "server_activate"):
            return server.RegionalServer(("127.0.0.1", 0), predictor)
    return server.RegionalServer(("127.0.0.1", 0), predictor)


class RegionalAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.model = server.load_model()
        cls.httpd = start_test_server(cls.model)
        if not MEMORY_TRANSPORT:
            cls.url = f"http://127.0.0.1:{cls.httpd.server_port}"
            cls.thread = Thread(target=cls.httpd.serve_forever, daemon=True)
            cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        if not MEMORY_TRANSPORT:
            cls.httpd.shutdown()
            cls.thread.join(timeout=5)
        cls.httpd.server_close()

    def response(self, path, data=None):
        if MEMORY_TRANSPORT:
            return buffered_request(self.httpd, path, data)
        request = Request(self.url + path, data=data)
        try:
            return urlopen(request, timeout=10)
        except HTTPError as error:
            return error

    def send(self, path, data=None):
        with self.response(path, data) as response:
            return response.status, json.load(response)

    def test_ready_and_pinned(self):
        status, payload = self.send("/api/status")
        self.assertEqual(status, HTTPStatus.OK)
        self.assertTrue(payload["ready"])
        self.assertEqual(payload["checkpoint_sha256"], server.CHECKPOINT_SHA256)
        self.assertEqual(server.sha256(server.ARTIFACT / "model.pt"), server.CHECKPOINT_SHA256)
        self.assertEqual(payload["classes"], self.model.classes)
        self.assertEqual(len(payload["classes"]), 125)
        self.assertEqual(len(payload["crops"]), 25)
        self.assertEqual(payload["model"]["version"], self.model.metadata["model_version"])
        self.assertEqual(payload["model"]["recipe"], "capture_quality")
        self.assertEqual(payload["state"], "ready")
        self.assertEqual(payload["model"]["parameter_count"], self.model.metadata["parameters"])
        self.assertEqual(payload["model"]["selected_epoch"], self.model.metadata["selected_epoch"])
        validation = payload["model"]["validation"]
        for key, expected in self.model.metadata["deployment_validation"].items():
            self.assertEqual(validation[key], expected)
        self.assertAlmostEqual(validation["weighted_f1"], 0.920200, places=6)
        with self.response("/") as response:
            self.assertIn("<title>LeafCheck Regional</title>", response.read().decode())

    def test_automatic_matches_standalone(self):
        image = FIXTURES / "rice-brown-spot-correct.jpg"
        status, payload = self.send("/api/predict/regional", image.read_bytes())
        self.assertEqual(status, HTTPStatus.OK)
        baseline = self.model.predict(image)
        self.assertEqual(payload["ranking"][0]["label"], "rice__brown_spot")
        self.assertEqual(payload["automatic_label"], baseline["label"])
        self.assertEqual(list(payload["class_scores"]), self.model.classes)
        max_difference = max(abs(score - baseline["class_scores"][label])
                             for label, score in payload["class_scores"].items())
        self.assertLessEqual(max_difference, 1e-5)

    def test_plant_filter_preserves_all_scores(self):
        image = (FIXTURES / "cucumber-healthy-wrong-crop.jpg").read_bytes()
        status, payload = self.send("/api/predict/regional?crop=cucumber", image)
        self.assertEqual(status, HTTPStatus.OK)
        self.assertEqual(payload["automatic_label"], "soybean__downy_mildew")
        self.assertEqual(payload["ranking"][0]["label"], "cucumber__angular_leaf_spot")
        self.assertEqual(len(payload["ranking"]), 5)
        for row in payload["ranking"]:
            self.assertTrue(row["label"].startswith("cucumber__"))
            self.assertEqual(row["score"], payload["class_scores"][row["label"]])

    def test_brief_status_skips_catalog_and_model_metadata(self):
        with self.response("/api/status") as response:
            detailed = response.read()
        with self.response("/api/status?brief=1") as response:
            brief = response.read()
        source = json.loads(detailed)
        self.assertEqual(json.loads(brief), {key: source[key] for key in ("ready", "state", "checkpoint_sha256")})
        self.assertLess(len(brief) * 5, len(detailed))
        groups = source["groups"].values()
        self.assertCountEqual([plant for group in groups for plant in group["plants"]], source["crops"])

    def test_group_crop_and_condition_filters_intersect_without_rescoring(self):
        image = (FIXTURES / "rice-brown-spot-correct.jpg").read_bytes()
        route = "/api/predict/regional"
        _, baseline = self.send(route, image)
        for parameters, expected in (
            ("group=field", [label for label in self.model.classes
                             if label.partition("__")[0] in self.httpd.groups["field"]["plants"]]),
            ("condition=brown_spot", ["rice__brown_spot", "soybean__brown_spot"]),
            ("group=field&crop=rice&condition=brown_spot", ["rice__brown_spot"]),
            ("group=vegetable&condition=early_blight", ["potato__early_blight", "tomato__early_blight"]),
        ):
            with self.subTest(parameters=parameters):
                status, scoped = self.send(f"{route}?{parameters}", image)
                self.assertEqual(status, HTTPStatus.OK)
                self.assertEqual(scoped["class_scores"], baseline["class_scores"])
                self.assertEqual(scoped["elapsed_ms"], 0.0)
                self.assertEqual(scoped["automatic_label"], baseline["automatic_label"])
                self.assertCountEqual([row["label"] for row in scoped["ranking"]], expected)
                for row in scoped["ranking"]:
                    self.assertEqual(row["score"], baseline["class_scores"][row["label"]])

    def test_incompatible_and_duplicate_scan_filters_return_errors(self):
        for parameters in (
            "group=fruit&crop=rice", "crop=apple&condition=brown_spot",
            "group=fruit&condition=early_blight", "group=unknown",
            "condition=", "crop=rice&crop=soybean",
        ):
            with self.subTest(parameters=parameters):
                status, result = self.send(f"/api/predict/regional?{parameters}", b"invalid image")
                self.assertEqual(status, HTTPStatus.BAD_REQUEST)
                self.assertNotIn("could not be read", result["error"])

    def test_common_photo_encodings(self):
        for mode, image_format in (("L", "PNG"), ("RGBA", "PNG"), ("RGB", "JPEG")):
            with self.subTest(mode=mode):
                buffer = BytesIO()
                image = Image.new(mode, (80, 48))
                if image_format == "JPEG":
                    exif = image.getexif()
                    exif[274] = 6
                    image.save(buffer, format=image_format, exif=exif)
                else:
                    image.save(buffer, format=image_format)
                status, payload = self.send("/api/predict/regional", buffer.getvalue())
                self.assertEqual(status, HTTPStatus.OK)
                self.assertEqual(len(payload["ranking"]), 125)

    def test_bad_inputs(self):
        route = "/api/predict/regional"
        gif = BytesIO()
        Image.new("RGB", (20, 20)).save(gif, format="GIF")
        for test_route, data, expected in (
            (route, b"broken JPEG", HTTPStatus.BAD_REQUEST),
            (route, gif.getvalue(), HTTPStatus.UNSUPPORTED_MEDIA_TYPE),
            (f"{route}?crop=not-a-crop", b"photo", HTTPStatus.BAD_REQUEST),
            ("/api/predict", b"photo", HTTPStatus.NOT_FOUND),
        ):
            with self.subTest(path=test_route, expected=expected):
                status, payload = self.send(test_route, data)
                self.assertEqual(status, expected)
                self.assertTrue(payload["error"])

    def test_crop_guide_catalog(self):
        status, guide = self.send("/crop-guide.json")
        self.assertEqual(status, HTTPStatus.OK)
        self.assertEqual(len(guide["crops"]), 25)
        acres = [entry["acres"] for entry in guide["crops"]]
        self.assertEqual(acres, sorted(acres, reverse=True))
        self.assertEqual(guide["crops"][1]["name"], "Hay and forage")
        self.assertNotIn("alfalfa_or_species_specific_forage", self.httpd.crops)
        self.assertTrue(set(guide["conditionNotes"]) <= set(self.model.classes))
        for row in guide["crops"] + guide["garden"]:
            self.assertIn(row["source"], guide["sources"])

    def test_upload_limits(self):
        route = "/api/predict/regional"
        self.assertEqual(self.send(route, b"")[0], HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        photo = BytesIO()
        Image.new("L", (6000, 4300)).save(photo, format="PNG")
        self.assertEqual(self.send(route, photo.getvalue())[0], HTTPStatus.REQUEST_ENTITY_TOO_LARGE)

    def test_missing_weights_rejected(self):
        with patch.object(server, "ARTIFACT", server.ROOT / "missing-model"):
            with self.assertRaises(FileNotFoundError):
                server.load_model()

    def test_repeat_prediction_uses_cache(self):
        image = (FIXTURES / "cucumber-healthy-wrong-crop.jpg").read_bytes()
        with self.httpd.model_lock:
            self.httpd.prediction_cache.clear()
        with patch.object(self.model, "predict", wraps=self.model.predict) as mock_predict:
            status_first, first = self.send("/api/predict/regional", image)
            status_second, second = self.send("/api/predict/regional?crop=cucumber", image)
            status_third, third = self.send("/api/predict/regional", image)
        self.assertEqual(status_first, HTTPStatus.OK)
        self.assertEqual(status_second, HTTPStatus.OK)
        self.assertEqual(status_third, HTTPStatus.OK)
        self.assertEqual(mock_predict.call_count, 1)
        self.assertEqual(second["automatic_label"], first["automatic_label"])
        self.assertEqual(second["class_scores"], first["class_scores"])
        self.assertEqual(second["crop"], "cucumber")
        self.assertEqual(second["elapsed_ms"], 0.0)
        self.assertEqual(len(second["ranking"]), 5)
        self.assertTrue(all(row["label"].startswith("cucumber__") for row in second["ranking"]))
        self.assertEqual(third["automatic_label"], first["automatic_label"])
        self.assertEqual(third["class_scores"], first["class_scores"])
        self.assertEqual(third["ranking"], first["ranking"])
        self.assertEqual(third["elapsed_ms"], 0.0)

    def test_cache_control_headers(self):
        with self.response("/api/status") as response:
            self.assertEqual(response.headers.get("Cache-Control"), "no-store")
        with self.response("/") as response:
            self.assertEqual(response.headers.get("Cache-Control"), "no-cache")

    def test_model_download_is_the_verified_checkpoint(self):
        with self.response("/api/model/checkpoint") as response:
            self.assertEqual(response.status, HTTPStatus.OK)
            self.assertIn("attachment;", response.headers["Content-Disposition"])
            self.assertEqual(response.read(), (server.ARTIFACT / "model.pt").read_bytes())

    def test_model_lifecycle_exposes_catalog_before_inference(self):
        with start_test_server(None) as httpd:
            with buffered_request(httpd, "/api/status") as response:
                status = json.load(response)
                self.assertEqual(status["state"], "initializing")
                self.assertFalse(status["ready"])
                self.assertEqual(status["classes"], self.model.classes)
            with buffered_request(httpd, "/api/predict/regional", b"photo") as response:
                self.assertEqual(response.status, HTTPStatus.SERVICE_UNAVAILABLE)
            httpd.model_error = True
            with buffered_request(httpd, "/api/status") as response:
                self.assertEqual(json.load(response)["state"], "limited")
            with buffered_request(httpd, "/api/model/checkpoint") as response:
                self.assertEqual(response.status, HTTPStatus.SERVICE_UNAVAILABLE)

    def test_error_status_recovers_after_successful_inference(self):
        data = (FIXTURES / "rice-brown-spot-correct.jpg").read_bytes()
        with self.httpd.model_lock:
            self.httpd.prediction_cache.clear()
        with patch.object(self.model, "predict", side_effect=RuntimeError("Test inference failure")):
            self.assertEqual(self.send("/api/predict/regional", data)[0], HTTPStatus.SERVICE_UNAVAILABLE)
            self.assertEqual(self.send("/api/status")[1]["state"], "limited")
        self.assertEqual(self.send("/api/predict/regional", data)[0], HTTPStatus.OK)
        self.assertEqual(self.send("/api/status")[1]["state"], "ready")

    def test_reference_notes_match_exact_model_labels(self):
        status, data = self.send("/field-notes.json")
        self.assertEqual(status, HTTPStatus.OK)
        self.assertEqual(set(data["crops"]), set(self.httpd.crops))
        self.assertLessEqual(set(data["conditions"]), set(self.model.classes))
        for condition in [data["healthy"], *data["conditions"].values()]:
            self.assertIn(condition["source"], data["sources"])
        for crop in data["crops"].values():
            for key in ("careSource", "regionalSource", "diagnosticSource"):
                if crop.get(key):
                    self.assertIn(crop[key], data["sources"])
