"""Reconcile saved paired development scores and report the regional study decision."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .common import atomic_json, sha256, utc_now, write_csv
from .data import split_rows
from .regional_refine import confidence_metrics, context, keyed, paired_interval, probabilities, read, summarize


FOCUS = (
    ('bell_pepper__bacterial_spot', 'tomato__septoria_leaf_spot'),
    ('tomato__septoria_leaf_spot', 'bell_pepper__bacterial_spot'),
    ('rice__leaf_blast', 'rice__healthy'),
    ('soybean__diabrotica_speciosa', 'soybean__caterpillar'),
)


def grouped_calibration(scores, labels, rows):
    """Screen temperature scaling on a disjoint fold of historical validation."""
    fit = np.array([int(keyed('temperature-v1:' + row['group_id'])[:8], 16) % 3 == 0 for row in rows])
    if not fit.any() or fit.all():
        raise ValueError('Calibration requires two nonempty folds of held-in validation groups')
    train_scores, train_labels = scores[fit], labels[fit]
    reference = confidence_metrics(probabilities(train_scores), train_labels)
    objective = []
    for temperature in np.linspace(1., 1.5, 51):
        result = confidence_metrics(probabilities(train_scores, temperature), train_labels)
        if result['nll'] <= reference['nll']:
            objective.append((result['brier'], float(temperature)))
    _, temperature = min(objective)
    held_scores, held_labels = scores[~fit], labels[~fit]
    assessment = {}
    for name, value in [('reference', 1.), ('scaled', temperature)]:
        p = probabilities(held_scores, value)
        confidence = p.max(1)
        ranked = np.argsort(-confidence, kind='stable')
        missed = held_labels != p.argmax(1)
        assessment[name] = confidence_metrics(p, held_labels)
        assessment[name]['matched_coverage_errors'] = {str(c): int(missed[ranked[:round(c * len(p))]].sum())
                                                         for c in (.70, .80, .90, 1.)}
    old, new = assessment['reference'], assessment['scaled']
    passes = (new['brier'] < old['brier'] and new['nll'] <= old['nll']
              and new['high_confidence_errors'] <= .90 * old['high_confidence_errors']
              and all(new['matched_coverage_errors'][key] <= count for key, count in old['matched_coverage_errors'].items()))
    return {**assessment, 'temperature': temperature, 'observed_confidence_gate_without_crop': passes,
            'fit_samples': int(fit.sum()), 'scored_samples': int((~fit).sum()),
            'scope': 'Historical development groups. This protocol leaves release calibration and field evaluation pending.'}


def compare(study, previous):
    artifact = previous / 'final'
    protocol = read(study / 'protocol.json')
    state = read(study / 'state.json')
    if state['registered_protocol_sha256'] != sha256(study / 'protocol.json'):
        raise ValueError('Development protocol changed')
    frozen, cache = context(artifact)
    if frozen['fingerprint'] != protocol['dataset_fingerprint'] or sha256(artifact / 'model.pt') != protocol['incumbent_sha256']:
        raise ValueError('Dataset or incumbent differs from the registered comparison')
    classes = frozen['classes']
    label_index = frozen['class_to_idx']
    actual = cache.labels
    membership = study / 'validation_members.csv'
    sources = {row['image_id']: row['source'] for row in split_rows('val', frozen['root'])}
    rows = [{'image_id': row['image_id'], 'group_id': row['group_id'],
             'class_name': row['class_name'], 'source': sources[row['image_id']],
             'file': row['output_relative_path']} for row in cache.rows]
    write_csv(membership, rows)
    member_hash = sha256(membership)
    crops = np.array([label.split('__', 1)[0] for label in classes])
    model_ids = {'incumbent': protocol['incumbent_sha256']}
    model_ids.update({name: result['checkpoint_sha256'] for name, result in state['results'].items()})
    metrics, predictions, deltas, failures = {}, [], [], []
    classes_report, sources_report = [], []
    by_source = {}
    for index, row in enumerate(rows):
        by_source.setdefault(row['source'], []).append(index)
    calibration = {}
    decisions = {}
    for name, checksum in model_ids.items():
        folder = study / 'scores' / name
        saved = read(folder / 'metrics.json')
        scores = np.load(folder / 'clean.npy', allow_pickle=False)
        if scores.shape != (len(cache), len(classes)) or not np.isfinite(scores).all() or saved['checkpoint_sha256'] != checksum:
            raise ValueError(f'Invalid or mismatched scores from {name}')
        measured = summarize(scores, actual, classes)
        for key in ('correct', 'macro_f1', 'wrong_crop', 'high_confidence_errors'):
            if not np.isclose(saved['clean'][key], measured[key], atol=1e-11, rtol=0):
                raise ValueError(f'Recomputed {key} differs for {name}')
        p = probabilities(scores)
        predicted = p.argmax(1)
        metrics[name] = {key: measured[key] for key in ('correct', 'sample_count', 'accuracy', 'macro_f1',
                                                        'wrong_crop', 'same_crop_wrong_condition', 'high_confidence_errors', 'brier', 'nll', 'zero_recall')}
        metrics[name].update(checkpoint_sha256=checksum, scores_sha256=sha256(folder / 'clean.npy'))
        classes_report.extend({'model': name, **record} for record in measured['per_class'])
        for source, indices in sorted(by_source.items()):
            source_metrics = summarize(scores[indices], actual[indices], classes)
            represented = [record for record in source_metrics['per_class'] if record['support']]
            sources_report.append({'model': name, 'source': source, 'represented_labels': len(represented),
                'represented_macro_f1': float(np.mean([record['f1'] for record in represented])),
                **{key: source_metrics[key] for key in ('correct', 'sample_count', 'accuracy', 'wrong_crop',
                     'same_crop_wrong_condition', 'high_confidence_errors', 'brier', 'nll')}})
        if name == 'incumbent':
            reference_predictions = predicted
            reference_metrics = measured
            calibration[name] = grouped_calibration(scores, actual, cache.rows)
        else:
            deltas.append({'model': name, 'incumbent_wrong_candidate_right': int(((reference_predictions != actual) & (predicted == actual)).sum()),
                           'incumbent_right_candidate_wrong': int(((reference_predictions == actual) & (predicted != actual)).sum())})
            if name == state['development_best']:
                calibration[name] = grouped_calibration(scores, actual, cache.rows)
            gates = protocol['gates']
            if 'high_support_crop_minimum_images' in gates:
                guards = development_guardrails(reference_metrics, measured, gates, classes)
                accuracy_change = measured['accuracy'] - reference_metrics['accuracy']
                f1_change = measured['macro_f1'] - reference_metrics['macro_f1']
                interval = paired_interval(cache, None, study / 'scores/incumbent', folder, ('clean',), confidence=.95)
                decisions[name] = {'accuracy_change': accuracy_change, 'macro_f1_change': f1_change,
                    'incumbent_group_paired_accuracy_interval_95': paired_accuracy_interval(actual, reference_predictions,
                                                                                          predicted, rows),
                    'incumbent_group_paired_macro_f1_interval_95': interval, 'regression_checks': guards,
                    'repeat_qualified': (accuracy_change >= gates['clean_accuracy_delta'] and f1_change >= gates['clean_macro_f1_delta']
                                         and guards['passes'] and interval[0] > 0.)}
        wrong_crop = crops[actual] != crops[predicted]
        for reference_name, predicted_name in FOCUS:
            if reference_name not in label_index or predicted_name not in label_index:
                continue
            true_group = actual == label_index[reference_name]
            false_pair = true_group & (predicted == label_index[predicted_name])
            failures.append({'model': name, 'reference': reference_name, 'confused_with': predicted_name,
                             'support': int(true_group.sum()), 'confusion_count': int(false_pair.sum()),
                             'wrong_crop_count': int((true_group & wrong_crop).sum()),
                             'groups_with_confusion': len({row['group_id'] for row, is_error in zip(cache.rows, false_pair, strict=True) if is_error})})
        for row, truth, guess, confidence in zip(cache.rows, actual, predicted, p.max(1), strict=True):
            predictions.append({'model': name, 'image_id': row['image_id'], 'reference': classes[truth],
                                'prediction': classes[guess], 'score': confidence})
    write_csv(study / 'paired_predictions.csv', predictions)
    write_csv(study / 'per_class_comparison.csv', classes_report)
    write_csv(study / 'per_source_comparison.csv', sources_report)
    write_csv(study / 'focus_confusions.csv', failures)
    atomic_json(study / 'grouped_calibration_comparison.json', calibration)
    coverage = Counter(row['group_id'] for row in cache.rows)
    intake = read(study / 'intake/source_decisions.json')
    summary = {'recorded_utc': utc_now(), 'dataset_fingerprint': frozen['fingerprint'],
               'validation_membership_sha256': member_hash, 'validation_groups': len(coverage),
               'predictions_sha256': sha256(study / 'paired_predictions.csv'),
               'primary_metric': 'macro F1 across all 125 labels', 'models': metrics, 'paired_changes': deltas,
               'development_promotion_checks': decisions,
               'eligible_fresh_field_groups': intake['eligible_fresh_field_groups'],
               'completed_comparisons': len(state['results']), 'status': state['status']}
    atomic_json(study / 'paired_development.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('previous', type=Path)
    args = parser.parse_args()
    compare(args.study, args.previous)


def development_guardrails(reference, candidate, rules, classes):
    first = {row['class_name']: row for row in reference['per_class']}
    second = {row['class_name']: row for row in candidate['per_class']}
    old = np.asarray(reference['confusion_matrix'])
    new = np.asarray(candidate['confusion_matrix'])
    if not np.array_equal(old.sum(1), new.sum(1)):
        raise ValueError('Development comparison changed reference class supports')
    crops = np.array([label.split('__', 1)[0] for label in classes])
    crop_summary = {}
    for crop in sorted(set(crops)):
        chosen = crops == crop
        support = int(old[chosen, :].sum())
        if support >= rules['high_support_crop_minimum_images']:
            crop_summary[crop] = {'support': support, 'accuracy_change': float((new.diagonal()[chosen].sum() - old.diagonal()[chosen].sum()) / support)}
    rare = [key for key, row in first.items() if 0 < row['support'] < rules['low_support_maximum_images_exclusive']]
    rare_change = float(np.mean([second[label]['f1'] - first[label]['f1'] for label in rare])) if rare else 0.
    passes = (all(item['accuracy_change'] >= -rules['maximum_high_support_crop_accuracy_loss'] for item in crop_summary.values())
              and rare_change >= -rules['maximum_low_support_mean_f1_loss'])
    return {'crop_deltas': crop_summary, 'low_support_labels': len(rare), 'low_support_mean_f1_change': rare_change, 'passes': passes}


def paired_accuracy_interval(actual, reference, candidate, members):
    _, groups = np.unique([row['group_id'] for row in members], return_inverse=True)
    support = np.bincount(groups)
    gain = np.bincount(groups, weights=(actual == candidate).astype(int) - (actual == reference))
    rng = np.random.default_rng(2347)
    ratios = []
    for _ in range(400):
        sampled = rng.integers(0, len(support), len(support))
        ratios.append(gain[sampled].sum() / support[sampled].sum())
    return np.percentile(ratios, [2.5, 97.5]).tolist()


if __name__ == '__main__':
    main()
