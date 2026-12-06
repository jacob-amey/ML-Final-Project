"""Verify and time the live comparison and dedicated Regional CNN upload modes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import time
from urllib.error import HTTPError

import numpy as np
from PIL import Image, ImageOps
import torch

from leafcheck.common import atomic_json, sha256, utc_now
from leafcheck.inference import Predictor
from leafcheck.regional_refine import read
from leafcheck.regional_release_check import request


def fixtures(registered, output):
    root = registered.resolve().parent
    cases = []
    for item in read(registered)['examples']:
        path = Path(item['image'])
        if sha256(path) != item['sha256']:
            raise ValueError('A registered timing original changed')
        cases.append((path, 'development original'))
    for name in ('rotated_exif.jpg', 'grayscale.png', 'alpha_transparent.png'):
        cases.append((root / 'demo_fixtures' / name, 'format fixture'))
    phone = output / 'phone_benchmark_fixtures'
    phone.mkdir(exist_ok=True)
    for index, (path, _) in enumerate(cases[:4]):
        large = phone / f'12mp-{index}.jpg'
        if not large.exists():
            with Image.open(path) as source:
                ImageOps.fit(ImageOps.exif_transpose(source).convert('RGB'), (4000, 3000)).save(large, quality=91)
        cases.append((large, '12-megapixel performance fixture derived from a development original'))
    return cases


def verify(url, artifact, registered, output, repetitions):
    torch.set_num_threads(4)
    model = Predictor(artifact, load_evaluation=False)
    app = request(url, '/api/status')
    key = 'regional125'
    regional = app['models'][key]
    if not regional['ready'] or regional['checkpoint_sha256'] != model.metadata['checkpoint_sha256'] or regional['classes'] != model.classes:
        raise ValueError('App does not have the expected frozen Regional CNN')
    cases = [(path, role, path.read_bytes(), 'image/png' if path.suffix == '.png' else 'image/jpeg')
             for path, role in fixtures(registered, output)]
    results = []
    endpoint = {'comparison': '/api/predict', 'regional_only': '/api/predict/regional'}
    standalone = {path: model.predict(path) for path, _, _, _ in cases}
    for repeat in range(repetitions + 1):
        for index, (path, role, data, mime) in enumerate(cases):
            for mode in endpoint if (index + repeat) % 2 else reversed(endpoint):
                start = time.perf_counter()
                scores = request(url, endpoint[mode], data, mime)['models']
                elapsed = (time.perf_counter() - start) * 1000
                expected = {key} if mode == 'regional_only' else set(app['models'])
                prediction = scores[key]
                control = standalone[path]
                if set(scores) != expected or prediction['label'] != control['label'] or list(prediction['class_scores']) != model.classes:
                    raise ValueError('Wrong response scope, prediction, or class ordering')
                delta = max(abs(prediction['class_scores'][name] - control['class_scores'][name]) for name in model.classes)
                if delta > 1e-5:
                    raise ValueError(f'{path.name} differs numerically from standalone inference')
                if repeat:
                    results.append({'file': str(path), 'sha256': sha256(path), 'role': role, 'mode': mode, 'repetition': repeat,
                                    'label': prediction['label'], 'top_score': prediction['score'], 'max_score_delta': delta,
                                    'http_ms': elapsed, 'reported_per_model_ms': {k: v.get('elapsed_ms') for k, v in scores.items()}})
    path, _, data, mime = cases[0]
    with ThreadPoolExecutor(max_workers=3) as pool:
        samples = list(pool.map(lambda _: request(url, endpoint['regional_only'], data, mime)['models'][key], range(6)))
    if any(row['class_scores'] != standalone[path]['class_scores'] for row in samples):
        raise ValueError('Concurrent regional results changed their scores')
    apple = {name: value for name, value in standalone[path]['class_scores'].items() if name.startswith('apple__')}
    for mode, key_name in [('regional_only', 'crop'), ('comparison', 'regional_crop')]:
        scoped = request(url, f'{endpoint[mode]}?{key_name}=apple', data, mime)['models'][key]
        if (scoped['crop'] != 'apple' or list(scoped['class_scores']) != list(apple)
                or scoped['label'] != max(apple, key=apple.__getitem__)
                or scoped['score'] != scoped['class_scores'][scoped['label']]
                or any(abs(scoped['class_scores'][name] - score) > 1e-5 for name, score in apple.items())):
            raise ValueError('Known apple changed score semantics or returned candidates outside the selected crop')
    errors = {}
    for route, body, expected in [(endpoint['regional_only'], b'invalid image', 400),
                                  (endpoint['regional_only'] + '?crop=unsupported', data, 400),
                                  (endpoint['regional_only'] + '?crop=apple&crop=potato', data, 400)]:
        try:
            request(url, route, body)
        except HTTPError as error:
            if error.code != expected:
                raise
            errors[route] = error.code
        else:
            raise ValueError('An invalid request unexpectedly succeeded')
    stages = []
    for path, role, content, _ in cases:
        t = time.perf_counter()
        with Image.open(BytesIO(content)) as raw:
            decoded = ImageOps.exif_transpose(raw).convert('RGB')
        decode = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        decoded.save(BytesIO(), format='PNG', compress_level=0)
        stages.append({'file': str(path), 'role': role, 'decode_ms': decode, 'lossless_encode_ms': (time.perf_counter()-t)*1000})
    by_mode = {}
    for mode in endpoint:
        times = [row['http_ms'] for row in results if row['mode'] == mode]
        by_mode[mode] = {'requests': len(times), 'median_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95))}
    atomic_json(output / 'regional_upload_modes.json', {'observed_utc': utc_now(), 'app_revision': app['app_revision'],
                'checkpoint_sha256': regional['checkpoint_sha256'], 'class_count': len(model.classes), 'app_url': url,
                'fixture_count': len(cases), 'six_concurrent_exact_replays': True, 'invalid_request_status': errors,
                'scope': 'Local HTTP uploads against the same process and checkpoint; alternating modes after warmup.',
                'timing': by_mode, 'decode_encode_microbenchmarks': stages, 'requests': results})
    print(by_mode, flush=True)


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--url', required=True)
    args.add_argument('--artifact', type=Path, required=True)
    args.add_argument('--fixtures', type=Path, required=True)
    args.add_argument('--output', type=Path, required=True)
    args.add_argument('--repetitions', type=int, default=4)
    options = args.parse_args()
    verify(options.url, options.artifact, options.fixtures, options.output, options.repetitions)
