"""Check the real HTTP server with the bundled inference runtime."""

from http import HTTPStatus
from io import BytesIO
import json
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image
import torch

import server


FIXTURES = server.ROOT / "demo-fixtures"


class RegionalAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.model = server.load_model()
        cls.httpd = server.RegionalServer(("127.0.0.1", 0), cls.model)
        cls.url = f"http://127.0.0.1:{cls.httpd.server_port}"
        cls.thread = Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)

    def send(self, path, data=None):
        request = Request(self.url + path, data=data)
        try:
            with urlopen(request, timeout=10) as response:
                return response.status, json.load(response)
        except HTTPError as error:
            with error:
                return error.code, json.load(error)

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
        self.assertEqual(payload["model"]["validation"], self.model.metadata["deployment_validation"])
        with urlopen(self.url + "/", timeout=5) as response:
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
        with urlopen(self.url + "/api/status", timeout=5) as response:
            self.assertEqual(response.headers.get("Cache-Control"), "no-store")
        with urlopen(self.url + "/", timeout=5) as response:
            self.assertEqual(response.headers.get("Cache-Control"), "public, max-age=300")
