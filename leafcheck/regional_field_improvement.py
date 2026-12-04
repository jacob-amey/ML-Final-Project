"""Resume the registered regional matched comparison without opening prior holdouts."""

import argparse
import fcntl
from pathlib import Path
import signal
import time

import torch

from .common import atomic_json, sha256, utc_now, write_csv
from .regional_optimize import resource_guard, wait_for_recharge
from .regional_refine import calibration, context, evaluate_one, paired_interval, read, stress_indices
from .regional_workflow import experiment, log
from .train import device_for


VALIDATION = ('correct', 'sample_count', 'accuracy', 'macro_f1', 'wrong_crop', 'same_crop_wrong_condition', 'high_confidence_errors', 'brier', 'nll')


def startup(study, previous, protocol):
    artifact = previous / 'final'
    weights = artifact / 'model.pt'
    overlay = study / 'overlay.json'
    manifest = read(overlay)
    if (manifest['base_fingerprint'] != protocol['dataset_fingerprint']
            or sha256(weights) != protocol['incumbent_sha256']
            or sha256(overlay) != protocol['overlay_sha256']):
        raise ValueError('The frozen model or released training data differs from the protocol')
    spec = protocol['training_pair']
    base = {**read(artifact / 'config.json'), 'seed': spec['seed'], 'learning_rate': spec['learning_rate'],
            'max_epochs': spec['epochs'], 'min_epochs': spec['epochs'], 'patience': spec['epochs'],
            'initial_checkpoint': {'path': str(weights), 'sha256': protocol['incumbent_sha256']},
            'augmentation': spec['augmentation']}
    previous_control = protocol.get('matched_control_study')
    manifest_path = Path(previous_control) / 'overlay.json' if previous_control else overlay
    if sha256(manifest_path) != sha256(overlay):
        raise ValueError('The matched control did not use the registered training overlay')
    common_addition = {'manifest': str(manifest_path), 'sha256': sha256(overlay)}
    if 'repeat_factor' in spec:
        common_addition['repeat_factor'] = spec['repeat_factor']
    recipes = []
    candidates = [('matched_control', 'matched_repeat', {}), ('field_added', 'new_field', {}),
                  ('bounded_group_weights', 'matched_repeat', {'regional_group_balance': True}),
                  ('frozen_batchnorm', 'matched_repeat', {'freeze_batchnorm_statistics': True}),
                  ('crop_auxiliary', 'matched_repeat', {'crop_loss_weight': .12})]
    for name, arm, update in candidates:
        if name not in protocol['arms']:
            continue
        recipe = {**base, 'experiment': name, 'training_addition': {**common_addition, 'arm': arm},
                  'regional_group_balance': False, **update}
        path = study / 'configs' / f'{name}.json'
        if path.exists() and read(path) != recipe:
            raise ValueError(f'Registered configuration changed for {name}')
        if not path.exists():
            atomic_json(path, recipe)
        recipes.append((name, recipe))
    if not recipes or set(protocol['arms']) != {name for name, _ in recipes} or recipes[0][0] != 'matched_control':
        raise ValueError('Register a matched control and only supported comparison arms')
    return artifact, recipes


def run(study, previous, hours, lock):
    protocol = read(study / 'protocol.json')
    artifact, recipes = startup(study, previous, protocol)
    path = study / 'state.json'
    state = read(path) if path.exists() else {'results': {}, 'incumbent': str(artifact), 'registered_protocol_sha256': sha256(study / 'protocol.json')}
    if state['registered_protocol_sha256'] != sha256(study / 'protocol.json'):
        raise ValueError('The experiment protocol changed')
    if state.get('status') == 'development_complete':
        log('Registered development comparisons are complete. See study results and the release decision.')
        return
    torch.set_num_threads(4)
    device = device_for('auto')
    frozen, validation = context(artifact)
    if frozen['fingerprint'] != protocol['dataset_fingerprint']:
        raise ValueError('Validation cache does not use the registered release')
    stress = stress_indices(validation)
    reference_dir = study / 'scores' / 'incumbent'
    if not reference_dir.exists():
        reference_dir.parent.mkdir(parents=True, exist_ok=True)
        reference_dir.symlink_to(previous / 'scores/capture_quality', target_is_directory=True)
    reference = read(reference_dir / 'metrics.json')
    if reference['checkpoint_sha256'] != protocol['incumbent_sha256']:
        raise ValueError('Saved validation reference does not match the incumbent')
    if ('incumbent_scores_sha256' in protocol
            and sha256(reference_dir / 'clean.npy') != protocol['incumbent_scores_sha256']):
        raise ValueError('The registered incumbent validation score array changed')
    deadline = time.time() + 3600 * hours
    try:
        for name, config in recipes:
            if name in state['results']:
                continue
            state.update(status='active', current=name, updated_utc=utc_now())
            atomic_json(path, state)
            if name == 'matched_control' and protocol.get('matched_control_study'):
                old = Path(protocol['matched_control_study'])
                directory = old / 'experiments/matched_control'
                scores = old / 'scores/matched_control'
                if (read(directory / 'config.json') != config
                        or sha256(directory / 'best_model.pt') != protocol['matched_control_checkpoint_sha256']
                        or sha256(scores / 'clean.npy') != protocol['matched_control_scores_sha256']):
                    raise ValueError('The completed matched control changed')
                current_link = study / 'scores' / name
                if not current_link.exists():
                    current_link.symlink_to(scores, target_is_directory=True)
                if current_link.resolve() != scores.resolve():
                    raise ValueError('Unexpected matched-control score source')
            else:
                directory = run_trial(study, name, config, deadline, lock)
            if directory is None:
                state.update(status='interrupted', stop_reason='registered training did not complete', updated_utc=utc_now())
                atomic_json(path, state)
                return
            status = read(directory / 'status.json')
            if not status['checkpoint_reload_verified'] or status['completed_epochs'] != config['max_epochs']:
                raise ValueError(f'Expected a complete, verified run for {name}')
            result = evaluate_one(study, artifact, validation, frozen, stress, name, directory / 'best_model.pt', device)
            clean = result['clean']
            control_name = 'incumbent' if name == 'matched_control' else 'matched_control'
            control = read(study / 'scores' / control_name / 'metrics.json')
            interval = paired_interval(validation, stress, study / 'scores' / control_name, study / 'scores' / name, ('clean',))
            clean_gain = clean['accuracy'] - reference['clean']['accuracy']
            macro_gain = clean['macro_f1'] - reference['clean']['macro_f1']
            clean_gate = clean_gain >= protocol['gates']['clean_accuracy_delta'] and macro_gain >= protocol['gates'].get('clean_macro_f1_delta', 0.)
            state['results'][name] = {'checkpoint_sha256': result['checkpoint_sha256'], 'training_status': status,
                                      'validation': {key: clean[key] for key in VALIDATION}, 'stress_f1': result['stress_mean_macro_f1'],
                                      'clean_gate_passed': clean_gate, 'comparison': control_name,
                                      'paired_group_macro_f1_interval_90': interval,
                                      'macro_f1_delta_from_control': clean['macro_f1'] - control['clean']['macro_f1']}
            state['development_best'] = max(state['results'], key=lambda key: state['results'][key]['validation']['macro_f1'])
            atomic_json(path, state)
            log(f"{name} finished with {clean['correct']}/{clean['sample_count']}, macro F1 {clean['macro_f1']:.6f}, clean gate {clean_gate}")
    except KeyboardInterrupt:
        state.update(status='interrupted', stop_reason='requested stop', updated_utc=utc_now())
        atomic_json(path, state)
        return
    rows = [{'model': 'incumbent', **{k: reference['clean'][k] for k in VALIDATION},
             'stress_f1': reference['stress_mean_macro_f1'], 'clean_gate_passed': ''}]
    for name, result in state['results'].items():
        rows.append({'model': name, **result['validation'], 'stress_f1': result['stress_f1'], 'clean_gate_passed': result['clean_gate_passed']})
    write_csv(study / 'development_comparison.csv', rows)
    calibration_record = calibration(study, validation, state['development_best'])
    atomic_json(study / 'calibration_diagnostic.json', {'development_candidate': state['development_best'],
                 'scope': 'Grouped historical validation diagnostic. Release calibration requires newly reserved groups.', **calibration_record})
    state.update(status='development_complete', current=None, updated_utc=utc_now(),
                 stop_reason='completed registered development comparisons; independent field confirmation support remains unresolved',
                 release='incumbent retained')
    atomic_json(path, state)
    log(state['stop_reason'])


def run_trial(study, name, config, deadline, lock):
    while wait_for_recharge(study, deadline, lambda: log(f'{name} waiting for AC recharge'), 900):
        workflow = {'run_states': {}}
        directory = experiment(workflow, study, config, name, lock, deadline - 180, lambda: resource_guard(study))
        if workflow.get('interruption') != 'battery charge below 18 percent':
            return directory
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('previous', type=Path)
    parser.add_argument('--hours', type=float, default=8.)
    opts = parser.parse_args()
    if opts.hours <= 0:
        parser.error('Hours must be positive')
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with (opts.study / 'training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(opts.study, opts.previous, opts.hours, lock)


if __name__ == '__main__':
    main()
