"""Screen added inference detail on the regional validation images only."""

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from .common import atomic_json, sha256, utc_now
from .data import PixelCache, build_cache
from .inference import Predictor
from .regional_refine import context, read, score_cache, summarize
from .regional_view_screen import score_batch_latency
from .train import device_for


def screen(study, artifact):
    spec = read(study / 'resolution_screen_protocol.json')
    result = study / 'resolution_screen.json'
    if result.exists():
        if read(result)['protocol_sha256'] != sha256(study / 'resolution_screen_protocol.json'):
            raise ValueError('Existing resolution screen uses a different protocol')
        return
    if read(study / 'state.json')['status'] != 'development_complete':
        raise ValueError('Finish the registered training queue before using the accelerator for the resolution screen')
    torch.set_num_threads(4)
    device = device_for('auto')
    frozen, original_cache = context(artifact)
    predictor = Predictor(artifact, str(device), load_evaluation=False)
    if predictor.metadata['checkpoint_sha256'] != spec['incumbent_checkpoint'] or frozen['fingerprint'] != spec['base_release']:
        raise ValueError('The registered model or data release changed')
    size = spec['candidate_resolution']
    cache_path = study / 'cache' / str(size)
    build_cache('val', size, frozen, workers=6, directory=cache_path)
    cache = PixelCache('val', size, frozen, directory=cache_path)
    if [row['image_id'] for row in cache.rows] != [row['image_id'] for row in original_cache.rows]:
        raise ValueError('The resolution cache does not preserve the exact validation order')
    predictor.spec = {**predictor.spec, 'input_size': size}
    scores = score_cache(predictor, cache, np.arange(len(cache)))
    np.save(study / 'resolution_scores.npy', scores, allow_pickle=False)
    metrics = summarize(scores, cache.labels, predictor.classes)
    reference_path = study / 'scores/incumbent/metrics.json'
    if sha256(reference_path) != spec['control_run_sha256']:
        raise ValueError('Incumbent scores changed after registration')
    reference = read(reference_path)['clean']
    gates = spec['acceptance']
    accuracy_change = metrics['accuracy'] - reference['accuracy']
    summary = {'recorded_utc': utc_now(), 'device': str(device), 'protocol_sha256': sha256(study / 'resolution_screen_protocol.json'),
               'scores_sha256': sha256(study / 'resolution_scores.npy'), 'validation': metrics,
               'accuracy_change': accuracy_change, 'macro_f1_change': metrics['macro_f1'] - reference['macro_f1'],
               'clean_gate_passed': accuracy_change >= gates['top_1_delta_gte'] and metrics['macro_f1'] >= reference['macro_f1'],
               'scope': 'Inference-only screen with identical weights and training normalization. Release confirmation is separate.'}
    for key in ('wrong_crop', 'high_confidence_errors'):
        reduction = gates['wrong_crop_reduction_gte' if key == 'wrong_crop' else 'inaccurate_high_score_reduction_gte']
        summary[f'{key}_gate_passed'] = metrics[key] <= (1 - reduction) * reference[key]
    if summary['clean_gate_passed']:
        score_batch_latency(study, artifact, candidate_size=size)
        summary['timing_file_sha256'] = sha256(study / 'resolution_latency.json')
    atomic_json(result, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('artifact', type=Path)
    opts = parser.parse_args()
    with (opts.study / 'training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        screen(opts.study, opts.artifact)


if __name__ == '__main__':
    main()
