"""Check a regional artifact through its real local upload endpoint."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image
import torch

from .common import ROOT, atomic_json, sha256, utc_now, write_csv
from .inference import Predictor
from .regional_refine import context, read
from .regional_refine_delivery import nonplant_probes

DEMO_CLASSES = ("apple__scab", "apple__healthy", "corn__northern_leaf_blight", "corn__healthy",
                "grape__black_measles", "grape__downy_mildew", "grape__healthy", "tomato__early_blight",
                "tomato__late_blight", "potato__late_blight", "rice__leaf_blast", "rice__healthy")


def register_demo(root, reference):
    output = root / "demo_manifest.json"
    if output.exists():
        return read(output)
    frozen, cache = context(reference)
    remaining = set(DEMO_CLASSES)
    examples = []
    for row in sorted(cache.rows, key=lambda item: hashlib.sha256(item["image_id"].encode()).digest()):
        name = row["class_name"]
        if name in remaining:
            path = Path(frozen["root"]) / row["output_relative_path"]
            examples.append({"image": str(path), "label": name, "sha256": sha256(path),
                             "image_id": row["image_id"], "role": "grouped_validation_functional_fixture"})
            remaining.remove(name)
    if remaining:
        raise ValueError(f"Regional validation lacks registered demo classes: {sorted(remaining)}")
    result = {"registered_utc": utc_now(), "dataset_fingerprint": frozen["fingerprint"], "examples": examples,
              "method": "Lowest image-ID hash in each preselected regional validation class. Functional coverage only."}
    atomic_json(output, result)
    return result


def independent_check(root, references, freeze):
    field = root / "field"
    if not (field / "field_freeze.json").exists():
        return None
    field_id = read(field / "field_freeze.json")
    if sha256(field / "manifest.csv") != field_id["manifest_sha256"] or sha256(field / "registration.json") != field_id["registration_sha256"]:
        raise ValueError("Independent field record changed")
    if field_id["dataset_fingerprint"] != freeze["dataset_fingerprint"]:
        raise ValueError("Independent field set was screened against a different release")
    output = root / "field_results.json"
    frozen_hash = sha256(root / "delivery_freeze.json")
    if output.exists():
        saved = read(output)
        if saved["deployment_freeze_sha256"] != frozen_hash or saved["predictions_sha256"] != sha256(root / "field_predictions.csv"):
            raise ValueError("Independent field result differs from its registered comparison")
        return saved
    with (field / "manifest.csv").open(newline="") as stream:
        images = [row for row in csv.DictReader(stream) if row["status"] == "included"]
    records = []
    by_model = {}
    for name, predictor in references.items():
        model_records = []
        for row in images:
            path = field / row["path"]
            if sha256(path) != row["sha256"]:
                raise ValueError("Field image has changed since its freeze")
            guess = predictor.predict(path)
            actual = row["class_name"]
            model_records.append({"model": name, "image_sha256": row["sha256"], "capture_date_proxy": row["capture_date_proxy"],
                                  "image": row["path"], "reference": actual, "label": guess["label"], "score": guess["score"],
                                  "supported": not actual.startswith("unsupported__"), "correct": actual == guess["label"]})
        records.extend(model_records)
        supported = [row for row in model_records if row["supported"]]
        unsupported = [row for row in model_records if not row["supported"]]
        actual, predicted, tp = (Counter(row[key] for row in supported if select(row)) for key, select in (
            ("reference", lambda _: True), ("label", lambda _: True), ("reference", lambda row: row["correct"])))
        by_model[name] = {"correct": sum(tp.values()), "support": len(supported), "eligible_labels": len(predictor.classes),
                          "accuracy": sum(tp.values()) / len(supported),
                          "macro_f1_represented": sum(2 * tp[c] / (actual[c] + predicted[c]) for c in actual) / len(actual),
                          "wrong_crop": sum(not row["label"].startswith("grape__") for row in supported),
                          "supported_class_counts": dict(actual), "correct_by_class": {key: tp[key] for key in actual},
                          "unsupported_high_score_count_at_0.9": sum(row["score"] >= .9 for row in unsupported),
                          "unsupported_support": len(unsupported)}
    predictions = root / "field_predictions.csv"
    write_csv(predictions, records)
    receipt = {"evaluated_utc": utc_now(), "source": field_id, "models": by_model,
               "deployment_freeze_sha256": frozen_hash, "predictions_sha256": sha256(predictions)}
    atomic_json(output, receipt)
    return receipt


def request(base, route, content=None, mime="image/jpeg"):
    headers = {"Content-Type": mime} if content is not None else {}
    with urlopen(Request(base + route, data=content, headers=headers), timeout=20) as response:
        return json.load(response)


def verify_api(root, artifact, reference, port, label="final"):
    model = Predictor(artifact, load_evaluation=False)
    manifest = register_demo(root, reference)
    base = f"http://127.0.0.1:{port}"
    if port:
        try:
            request(base, "/api/status")
        except (OSError, URLError):
            pass
        else:
            raise RuntimeError(f"Verification port {port} is already in use")
    env = {**os.environ, "LEAFCHECK_REGIONAL_ARTIFACT": str(artifact)}
    env.pop("LEAFCHECK_FIELD_STUDY", None)
    with (root / "logs" / f"release_app_{label}.log").open("w") as app_log:
        server = subprocess.Popen([sys.executable, str(ROOT / "leafcheck-demo/backend/server.py"), "--port", str(port)],
                                  env=env, cwd=ROOT, stdout=app_log, stderr=subprocess.STDOUT)
        try:
            for _ in range(40):
                if server.poll() is not None:
                    raise RuntimeError("Owned server exited before becoming ready")
                try:
                    status = request(base, "/api/status")
                    break
                except (OSError, URLError):
                    time.sleep(.25)
            else:
                raise RuntimeError("Owned server never became ready")
            regional = status["models"]["regional125"]
            if not regional["ready"] or regional["checkpoint_sha256"] != model.metadata["checkpoint_sha256"] or regional["classes"] != model.classes:
                raise ValueError("Server did not load the requested frozen regional CNN")
            cases = [(row["role"], Path(row["image"]), row["label"], row["sha256"])
                     for row in manifest["examples"]]
            if label == "final" and (root / "field_results.json").exists():
                field = root / "field"
                with (field / "manifest.csv").open(newline="") as stream:
                    rows = sorted(csv.DictReader(stream), key=lambda row: row["sha256"])
                by_class = {}
                for row in rows:
                    if row["status"] == "included":
                        by_class.setdefault(row["class_name"], row)
                cases.extend(("field_functional_fixture", field / row["path"], name, row["sha256"])
                             for name, row in by_class.items())
            fixtures = root / "demo_fixtures"
            fixtures.mkdir(exist_ok=True)
            sample = cases[0][1]
            with Image.open(sample) as original:
                exif = Image.Exif(); exif[274] = 6
                transparent = original.convert("RGBA")
                alpha = Image.new("L", original.size, 255)
                alpha.paste(0, (0, 0, max(1, original.width // 8), original.height))
                transparent.putalpha(alpha)
                artifacts = (("rotated_exif.jpg", original.convert("RGB"), {"exif": exif}),
                             ("grayscale.png", original.convert("L"), {}), ("alpha_transparent.png", transparent, {}),
                             ("nonplant_gray.png", Image.new("RGB", (224, 224), (128, 128, 128)), {}))
                for filename, image, options in artifacts:
                    path = fixtures / filename
                    image.save(path, **options)
                    cases.append(("format_or_nonplant_probe", path, None, sha256(path)))
            receipt = []
            for role, image, expected, digest in cases:
                content = image.read_bytes()
                if sha256(image) != digest:
                    raise ValueError("Demo photo does not match registration")
                standalone = model.predict(image)
                mime = "image/png" if image.suffix.lower() == ".png" else "image/jpeg"
                sent = time.perf_counter()
                prediction = request(base, "/api/predict", content, mime)["models"]["regional125"]
                round_trip = (time.perf_counter() - sent) * 1000
                if prediction["label"] != standalone["label"] or list(prediction["class_scores"]) != model.classes:
                    raise ValueError("Upload label order differs from standalone inference")
                error = max(abs(val - standalone["class_scores"][key]) for key, val in prediction["class_scores"].items())
                if error > 1e-5:
                    raise ValueError(f"Upload score mismatch: {error}")
                receipt.append({"file": str(image), "role": role, "reference": expected, "prediction": prediction["label"],
                                "top_score": prediction["score"], "latency_ms": prediction["elapsed_ms"],
                                "comparison_http_round_trip_ms": round_trip, "max_score_difference": error})
            with ThreadPoolExecutor(max_workers=3) as pool:
                repeated = list(pool.map(lambda _: request(base, "/api/predict", sample.read_bytes())["models"]["regional125"], range(6)))
            if not all(row["label"] == receipt[0]["prediction"] and row["score"] == receipt[0]["top_score"] for row in repeated):
                raise ValueError("Repeated uploads were inconsistent")
            try:
                request(base, "/api/predict", b"unreadable jpeg")
                raise ValueError("Invalid upload returned success")
            except HTTPError as error:
                if error.code != 400:
                    raise
                message = json.load(error)["error"]
            result = {"verified_utc": utc_now(), "artifact": str(artifact), "checkpoint_sha256": regional["checkpoint_sha256"],
                      "app_revision": status["app_revision"], "ready_models": [key for key, value in status["models"].items() if value["ready"]],
                      "cases": receipt, "parallel_repeated_calls": len(repeated), "invalid_http_status": 400, "invalid_error": message,
                      "median_comparison_http_round_trip_ms": statistics.median(row["comparison_http_round_trip_ms"] for row in receipt),
                      "unsupported_synthetic_probes": nonplant_probes(artifact)}
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGINT)
                try:
                    server.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    server.terminate()
                    server.wait(timeout=8)
    return result


def freeze_study(root, previous):
    state = read(root / "state.json")
    if state["status"] != "idle" or state["stop_reason"] != "queue exhausted" or any(entry["decision"] in {
            "training", "interrupted", "failed", "awaiting seed repeat"} for entry in state["history"].values()):
        raise ValueError("Complete or resolve the recorded development queue before freezing")
    anchor = previous / "final"
    artifact = Path(state["artifact"])
    manifest = read(artifact / "artifact.json")
    path = root / "delivery_freeze.json"
    expected = {"champion": state["champion"], "artifact": str(artifact), "original_checkpoint_sha256": sha256(previous.parent / "model-study/final/model.pt"),
                "checkpoint_sha256": sha256(artifact / "model.pt"), "dataset_fingerprint": manifest["dataset_fingerprint"],
                "inference_policy": manifest["inference_policy"], "experiment_protocol_sha256": sha256(root / "protocol.json")}
    if path.exists():
        freeze = read(path)
        if any(freeze[key] != value for key, value in expected.items()):
            raise ValueError("A new champion would change an already opened confirmation")
    else:
        freeze = {**expected, "frozen_utc": utc_now()}
        atomic_json(path, freeze)
    return artifact, anchor, freeze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8776)
    parser.add_argument("--app-only", action="store_true", help="Verify the previous champion without freezing or using new field photos")
    options = parser.parse_args()
    torch.set_num_threads(4)
    root, previous = options.root.resolve(), options.previous.resolve()
    if options.app_only:
        artifact = anchor = previous / "final"
        field = None
    else:
        with (root / "optimization.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.exit(2, "The training coordinator still owns this study.\n")
            artifact, anchor, freeze = freeze_study(root, previous)
        model_paths = {"original": previous.parent / "model-study/final", "previous_champion": anchor, "final": artifact}
        references = {name: Predictor(path, load_evaluation=False) for name, path in model_paths.items()}
        field = independent_check(root, references, freeze)
    label = "preflight" if options.app_only else "final"
    api = verify_api(root, artifact, anchor, options.port, label)
    api_file = "demo_preflight_api_verification.json" if options.app_only else "demo_api_verification.json"
    atomic_json(root / api_file, api)
    scored = [row for row in api["cases"] if row["role"] == "grouped_validation_functional_fixture"]
    lines = ["# Regional LeafCheck demonstration readiness", "", f"Verified checkpoint `{api['checkpoint_sha256']}` and app revision `{api['app_revision']}`.", "",
             f"The local HTTP upload endpoint matched all 125 ordered standalone scores on {len(api['cases'])} cases, including EXIF, grayscale and alpha tests. "
             f"All {api['parallel_repeated_calls']} repeated concurrent calls agreed. Invalid bytes returned HTTP {api['invalid_http_status']}.",
             f"Median loopback round trip for the complete comparison was {api['median_comparison_http_round_trip_ms']:.1f} ms on this Mac.",
             f"Result-independent validation fixtures produced {sum(row['reference'] == row['prediction'] for row in scored)}/{len(scored)} correct top labels. These are functional examples and are part of development validation."]
    if field:
        lines.extend(["", "## Separate Portuguese vineyard field confirmation", ""])
        for name, row in field["models"].items():
            lines.append(f"- {name} classified {row['correct']}/{row['support']} supported field images correctly. Macro F1 over three represented labels was {row['macro_f1_represented']:.4f}. "
                         f"Of {row['unsupported_support']} images from unsupported diagnoses, {row['unsupported_high_score_count_at_0.9']} produced top scores at or above 0.9.")
        lines.extend(["", "[Publisher record](https://zenodo.org/records/17343474) · [Matched field scores](field_results.json)"])
        field_replays = sum(row["role"] == "field_functional_fixture" for row in api["cases"])
        lines.append(f"The upload replay includes {field_replays} field fixtures selected by file checksum across the supported and unsupported folders.")
    elif not options.app_only:
        lines.extend(["", "The independent vineyard intake is pending. The frozen artifact can be evaluated once the screened cohort is ready."])
    lines.extend(["", f"[Recorded uploads]({api_file}) · [Result-independent demo membership](demo_manifest.json)", ""])
    report_file = "DEMO_PREFLIGHT.md" if options.app_only else "DEMO_READINESS.md"
    (root / report_file).write_text("\n".join(lines))
    print(f"Verified {len(api['cases'])} upload cases, model {api['checkpoint_sha256'][:12]}", flush=True)


if __name__ == "__main__":
    main()
