"""Score a sealed development-only intake with all regional outputs enabled."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
import torch

from leafcheck.common import atomic_json, sha256, utc_now, write_csv
from leafcheck.inference import Predictor
from leafcheck.regional_refine import load_predictor, probabilities, read, summarize


def score(group, anchor, name, checkpoint, output):
    freeze = read(group / 'freeze.json')
    manifest = group / 'manifest.csv'
    if freeze['role'] != 'field_development' or sha256(manifest) != freeze['manifest_sha256']:
        raise ValueError('Expected the registered development cohort and exact membership')
    torch.set_num_threads(2)
    predictor = Predictor(anchor, load_evaluation=False) if checkpoint is None else load_predictor(anchor, checkpoint, 'cpu')
    mapping = read(anchor / 'class_to_idx.json')
    if (predictor.metadata['dataset_fingerprint'] != freeze['dataset_fingerprint'] or len(mapping) != 125
            or {key: i for i, key in enumerate(predictor.classes)} != mapping
            or predictor.spec != read(anchor / 'preprocessing.json')):
        raise ValueError('Field development uses the existing regional dataset and label order')
    checkpoint_hash = predictor.metadata['checkpoint_sha256']
    predictions = output / f'{name}_predictions.csv'
    receipt = output / f'{name}.json'
    if receipt.exists():
        saved = read(receipt)
        if (saved['checkpoint_sha256'] != checkpoint_hash or saved['membership_sha256'] != freeze['manifest_sha256']
                or sha256(predictions) != saved['predictions_sha256']):
            raise ValueError('Existing field score evidence differs from the requested model or cohort')
        print(name, saved['metrics']['all']['correct'], freeze['samples'], '(verified saved scores)', flush=True)
        return
    classes = {key: i for i, key in enumerate(predictor.classes)}
    with manifest.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != freeze['samples'] or len({row['sha256'] for row in rows}) != len(rows):
        raise ValueError('The field-development membership differs from its freeze')
    columns = []
    for row in rows:
        path = Path(row['path'])
        if sha256(path) != row['sha256']:
            raise ValueError(f'Field development photo changed: {path}')
        columns.append(predictor.logits(path).numpy()[0])
    logits = np.stack(columns)
    if not np.isfinite(logits).all():
        raise ValueError('Non-finite field development scores')
    y = np.asarray([classes[row['label']] for row in rows], dtype=np.int64)
    p = probabilities(logits)
    predicted = p.argmax(1)
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row['source']].append(index)
    receipts = {}
    for label, indices in [('all', list(range(len(rows)))), *sorted(groups.items())]:
        values = summarize(logits[indices], y[indices], predictor.classes)
        represented = [x for x in values['per_class'] if x['support']]
        receipts[label] = {key: values[key] for key in ('correct', 'sample_count', 'accuracy', 'wrong_crop',
                           'same_crop_wrong_condition', 'high_confidence_errors', 'brier', 'nll')}
        receipts[label].update(represented_macro_f1=float(np.mean([x['f1'] for x in represented])), per_class=represented,
                               publisher_groups=len({rows[i]['group_id'] for i in indices}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(predictions, [{**row, 'prediction': predictor.classes[predicted[i]], 'score': float(p[i].max())}
                            for i, row in enumerate(rows)])
    atomic_json(receipt, {'observed_utc': utc_now(), 'scope': 'Publisher-level development diagnostic only',
                'release_confirmation': False, 'prediction_outputs': len(classes), 'checkpoint_sha256': checkpoint_hash,
                'membership_sha256': sha256(manifest), 'predictions_sha256': sha256(predictions), 'metrics': receipts})
    print(name, receipts['all']['correct'], len(rows), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort', type=Path)
    parser.add_argument('anchor', type=Path)
    parser.add_argument('name')
    parser.add_argument('output', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    arguments = parser.parse_args()
    score(arguments.cohort, arguments.anchor, arguments.name, arguments.checkpoint, arguments.output)
