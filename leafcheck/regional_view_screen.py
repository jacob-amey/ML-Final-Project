"""Compare registered orientation policies on the existing regional validation split."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError

import numpy as np
import torch

from .common import ROOT, atomic_json, sha256, utc_now
from .inference import Predictor
from .preprocessing import prepare_batch
from .regional_refine import context, read, summarize
from .regional_refine_delivery import profile
from .scoring import PredictionScores
from .train import device_for


@torch.inference_mode()
def score(directory, artifact, options):
    release, cache = context(artifact)
    device = device_for("auto")
    torch.set_num_threads(4)
    predictor = Predictor(artifact, str(device), load_evaluation=False)
    identity = predictor.metadata["checkpoint_sha256"]
    if identity != options["incumbent_sha256"] or release["fingerprint"] != options["dataset_fingerprint"]:
        raise ValueError("Validation release or checkpoint differs from the registered study")
    policies = options["initial_policy_screen"]["policies"]
    views = sorted({view for indices in policies.values() for view in indices})
    output = {name: [] for name in policies}
    for start in range(0, len(cache), 256):
        raw, _ = cache.batch(np.arange(start, min(start + 256, len(cache))))
        image = prepare_batch(raw, predictor.spec, device)
        mirror = image.flip(-1) if any(view >= 4 for view in views) else None
        transformed = {
            view: predictor.model(torch.rot90(mirror if view >= 4 else image, view % 4, (-2, -1))
                                  .contiguous(memory_format=torch.channels_last)).log_softmax(1)
            for view in views
        }
        for name, indices in policies.items():
            logits = transformed[indices[0]]
            for view in indices[1:]:
                logits = torch.logaddexp(logits, transformed[view])
            output[name].append(logits.cpu().numpy())
        if start % 4096 == 0:
            print(f"Scored {min(start + 256, len(cache)):,}/{len(cache):,} validation images on {device}", flush=True)
    with (directory / "view_scores.npz").open("wb") as stream:
        np.savez_compressed(stream, **{name: np.concatenate(chunks) for name, chunks in output.items()})
    with np.load(directory / "view_scores.npz", allow_pickle=False) as predictions:
        metrics = {name: summarize(predictions[name], cache.labels, predictor.classes) for name in policies}
    expected = read(artifact / "freeze.json")["deployment_validation"]
    observed = metrics["eight"]
    if observed["correct"] != expected["correct"] or abs(observed["macro_f1"] - expected["macro_f1"]) > 1e-10:
        raise ValueError("Eight-view baseline did not reproduce the saved metrics")
    sample = Path(release["root"]) / cache.rows[0]["output_relative_path"]
    timing = {name: profile(artifact, sample, {"name": "d4_subset_probability_mean", "views": views})
              for name, views in policies.items()}
    atomic_json(directory / "view_screen.json", {"recorded_utc": utc_now(), "device": str(device),
                "inference_comparison": metrics, "timing_one_fixture": timing,
                "dataset_fingerprint": release["fingerprint"], "checkpoint_sha256": identity,
                "scores_sha256": sha256(directory / "view_scores.npz")})


def score_batch_latency(directory, artifact, candidate_size=None):
    from .preprocessing import image_tensor

    torch.set_num_threads(4)
    predictor = Predictor(artifact, load_evaluation=False)
    model_id = predictor.metadata['checkpoint_sha256']
    registered = read(directory / 'demo_manifest.json')
    paths = [Path(row['image']) for row in registered['examples']]
    if any(sha256(path) != row['sha256'] for path, row in zip(paths, registered['examples'], strict=True)):
        raise ValueError('The timing fixture bytes changed')
    reference = predictor.scoring_model
    candidate = PredictionScores(predictor.model, {**predictor.policy, 'batch_views': True}).eval()
    reference_spec = predictor.spec
    candidate_spec = {**reference_spec, 'input_size': candidate_size} if candidate_size else reference_spec
    timings = {'reference': [], 'batched': []}
    max_difference = 0.
    same_labels = True
    with torch.inference_mode():
        for path in paths:
            image = image_tensor(path, predictor.spec, 'cpu')
            new_image = image_tensor(path, candidate_spec, 'cpu') if candidate_size else image
            old, new = reference(image).softmax(1), candidate(new_image).softmax(1)
            max_difference = max(max_difference, (old - new).abs().max().item())
            same_labels &= old.argmax(1).item() == new.argmax(1).item()
        policies = [('reference', reference, reference_spec), ('batched', candidate, candidate_spec)]
        for repeat in range(5):
            for index, path in enumerate(paths):
                for name, policy, spec in policies if (index + repeat) % 2 else reversed(policies):
                    predictor.scoring_model = policy
                    predictor.spec = spec
                    timings[name].append(predictor.predict(path)['elapsed_ms'])
    result = {name: {'calls': len(times), 'p50_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95))}
              for name, times in timings.items()}
    reduction = 1 - result['batched']['p95_ms'] / result['reference']['p95_ms']
    report = directory / ('resolution_latency.json' if candidate_size else 'batched_view_implementation.json')
    atomic_json(report, {
        'checkpoint_sha256': model_id, 'demo_manifest_sha256': sha256(directory / 'demo_manifest.json'),
        'threads': torch.get_num_threads(), 'results': result, 'p95_reduction': reduction,
        'reference_input_size': reference_spec['input_size'], 'candidate_input_size': candidate_spec['input_size'],
        'latency_gate_passed': reduction >= .15,
        'max_abs_score_error': max_difference, 'all_top_labels_match': same_labels,
        'screen_passed': reduction >= .15 and max_difference <= 1e-5 and same_labels,
        'scope': 'Warm single-photo CPU file decode and inference on registered development fixtures.'})


def staged_batch_runtime(directory, artifact):
    """Make a disposable, independently checksummed upload timing fixture."""
    stage = directory / 'runtime_batched' / 'final'
    stage.mkdir(parents=True, exist_ok=True)
    reference = read(artifact / 'artifact.json')
    freeze = read(artifact / 'freeze.json')
    files = {}
    scorer = 'runtime/leafcheck/scoring.py'
    for relative, digest in reference['files'].items():
        source = artifact / relative
        if sha256(source) != digest:
            raise ValueError(f'Incumbent runtime changed: {relative}')
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / 'leafcheck/scoring.py' if relative == scorer else source, target)
        files[relative] = sha256(target)
    policy = {**reference['inference_policy'], 'batch_views': True}
    atomic_json(stage / 'freeze.json', {**freeze, 'inference_policy': policy, 'purpose': 'Development timing fixture'})
    atomic_json(stage / 'artifact.json', {**reference, 'inference_policy': policy, 'files': files})
    return stage


def upload_server(exits, directory, artifact, name):
    from .regional_release_check import request

    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    address = f'http://127.0.0.1:{port}'
    env = {**os.environ, 'LEAFCHECK_REGIONAL_ARTIFACT': str(artifact)}
    env.pop('LEAFCHECK_FIELD_STUDY', None)
    log = exits.enter_context((directory / 'logs' / f'app_latency_{name}.log').open('w'))
    server = subprocess.Popen([sys.executable, 'leafcheck-demo/backend/server.py', '--port', str(port)],
                              env=env, cwd=ROOT, stdout=log, stderr=log)

    def stop():
        if server.poll() is None:
            server.send_signal(signal.SIGINT)
            try:
                server.wait(timeout=8)
            except subprocess.TimeoutExpired:
                server.terminate()
                server.wait(timeout=8)

    exits.callback(stop)
    for _ in range(40):
        if server.poll() is not None:
            break
        try:
            status = request(address, '/api/status')
            if not status['models']['regional125']['ready']:
                raise ValueError(f'{name} could not load the checked runtime. See {log.name}.')
            return address, status
        except URLError:
            time.sleep(.25)
    raise RuntimeError(f'{name} upload runtime did not start. See {log.name}.')


def score_upload_latency(directory, artifact):
    from .regional_release_check import request

    stage = staged_batch_runtime(directory, artifact)
    metadata = read(artifact / 'artifact.json')
    registered = read(directory / 'demo_manifest.json')
    fixtures = [(Path(row['image']), row['sha256']) for row in registered['examples']]
    fixtures.extend((p, sha256(p)) for p in sorted((directory / 'demo_fixtures').glob('*')) if p.is_file())
    if any(sha256(p) != digest for p, digest in fixtures):
        raise ValueError('The upload timing fixture bytes changed')
    cases = [(p, p.read_bytes()) for p, _ in fixtures]
    result = {'reference': [], 'batched': []}
    max_difference = 0.
    with ExitStack() as exits:
        servers = {name: upload_server(exits, directory, path, name)
                   for name, path in [('reference', artifact), ('batched', stage)]}
        anchor_classes = servers['reference'][1]['models']['regional125']['classes']
        for _, status in servers.values():
            active = status['models']['regional125']
            if active['checkpoint_sha256'] != metadata['checkpoint_sha256'] or active['classes'] != anchor_classes:
                raise ValueError('Upload runtime checkpoint or class order differs')
        for repeat in range(4):
            for index, (path, content) in enumerate(cases):
                mime = 'image/png' if path.suffix.lower() == '.png' else 'image/jpeg'
                scores = {}
                for name in servers if (repeat + index) % 2 else reversed(servers):
                    start = time.perf_counter()
                    scores[name] = request(servers[name][0], '/api/predict', content, mime)['models']['regional125']
                    if repeat:
                        result[name].append((time.perf_counter() - start) * 1000)
                old, new = scores['reference'], scores['batched']
                if old['label'] != new['label'] or any(list(x['class_scores']) != anchor_classes for x in (old, new)):
                    raise ValueError('Batched upload changed the top label or class order')
                max_difference = max(max_difference, max(abs(old['class_scores'][key] - new['class_scores'][key])
                                                         for key in anchor_classes))
    timing = {name: {'calls': len(times), 'p50_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95))}
              for name, times in result.items()}
    atomic_json(directory / 'app_policy_latency.json', {
        'results': timing, 'max_abs_score_delta': max_difference, 'unchanged_label_and_order_all_cases': True,
        'checkpoint_sha256': metadata['checkpoint_sha256'],
        'app_revisions': {name: status['app_revision'] for name, (_, status) in servers.items()},
        'staged_manifest_sha256': sha256(stage / 'artifact.json'),
        'fixture_count': len(fixtures), 'scope': 'Full local comparison endpoint. Alternating methods, three timed calls per fixture after warmup.'})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, required=True)
    cli.add_argument("--artifact", type=Path, required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--batch-latency", action="store_true", help="Time batched CPU views on the registered demo photos")
    mode.add_argument("--upload-latency", action="store_true", help="Compare complete uploads with a staged batched CPU runtime")
    args = cli.parse_args()
    if args.batch_latency:
        score_batch_latency(args.study, args.artifact)
    elif args.upload_latency:
        score_upload_latency(args.study, args.artifact)
    else:
        score(args.study, args.artifact, read(args.study / "protocol.json"))


if __name__ == "__main__":
    main()
