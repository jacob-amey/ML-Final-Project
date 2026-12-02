"""Stage Digital Green photos and seal reviewed additions for regional training."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import re
import subprocess
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from leafcheck.common import atomic_json, sha256, utc_now, write_csv
from leafcheck.regional_refine import read
from scripts.prepare_regional_field_overlay import protection_catalog


PUBLISHER = 'Digital Green / Farmer.Chat'
SOURCE = 'https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images'
REVISION = '2b18be861bddeb525c83cf2d7e07eb7f649dfed9'
GROUP = 'digigreen-2026:publisher'
LABELS = {
    ('cucumber', 'healthy'): 'cucumber__healthy',
    ('maize', 'healthy'): 'corn__healthy',
    ('maize', 'turcicum leaf blight'): 'corn__northern_leaf_blight',
    ('onion', 'healthy'): 'onion__healthy',
    ('onion', 'purple blotch'): 'onion__purple_blotch',
    ('pea', 'healthy'): 'pea__fresh_leaf',
    ('pea', 'powdery mildew'): 'pea__powdery_mildew',
    ('potato', 'early blight'): 'potato__early_blight',
    ('potato', 'healthy'): 'potato__healthy',
    ('potato', 'late blight'): 'potato__late_blight',
    ('pumpkin', 'healthy'): 'pumpkin__healthy',
    ('pumpkin', 'mosaic virus'): 'pumpkin__mosaic_virus',
    ('pumpkin', 'powdery mildew'): 'pumpkin__powdery_mildew',
    ('rice', 'brown spot'): 'rice__brown_spot',
    ('rice', 'healthy'): 'rice__healthy',
    ('soybean', 'healthy'): 'soybean__healthy',
    ('squash', 'powdery mildew'): 'squash__powdery_mildew',
    ('strawberry', 'healthy'): 'strawberry__healthy',
    ('tomato', 'early blight'): 'tomato__early_blight',
    ('tomato', 'healthy'): 'tomato__healthy',
    ('tomato', 'late blight'): 'tomato__late_blight',
    ('wheat', 'healthy'): 'wheat__healthy',
    ('wheat', 'loose smut'): 'wheat__loose_smut',
    ('wheat', 'stripe rust'): 'wheat__yellow_rust',
}


def acquire(study):
    directory = study / 'intake/digigreen'
    directory.mkdir(parents=True, exist_ok=True)

    def download(url, path):
        if not path.is_file():
            temporary = path.with_suffix('.part')
            subprocess.run(['curl', '-fLsS', '--max-time', '35', '--retry', '2', url, '-o', str(temporary)], check=True)
            temporary.replace(path)

    download('https://huggingface.co/api/datasets/DigiGreen/Crop_Disease_Images/revision/' + REVISION,
             directory / 'pinned_publisher.json')
    publisher = read(directory / 'pinned_publisher.json')
    if publisher['sha'] != REVISION or publisher['cardData']['license'] != 'cc-by-4.0':
        raise ValueError('The publisher version or reuse terms changed')
    base = f'{SOURCE}/resolve/{REVISION}'
    annotations = directory / 'annotations.csv'
    download(f'{base}/annotations.csv', annotations)
    with annotations.open(newline='') as stream:
        originals = defaultdict(list)
        for row in csv.DictReader(stream):
            originals[row['image_file']].append(row)
    targets = []
    for filename, reviews in sorted(originals.items()):
        if not re.fullmatch(r'images/[0-9]{5}\.jpg', filename):
            raise ValueError(f'Invalid source filename {filename}')
        assignments = {(r['crop'].strip().casefold(), r['diagnosis'].strip().casefold()) for r in reviews}
        if len(assignments) != 1:
            continue
        assignment = assignments.pop()
        mapped = LABELS.get(assignment)
        if mapped is None:
            continue
        target = directory / filename
        target.parent.mkdir(exist_ok=True)
        first = reviews[0]
        targets.append({'source': PUBLISHER, 'source_page': SOURCE, 'revision': REVISION, 'credit': PUBLISHER,
                        'license': 'CC BY 4.0', 'member_id': filename, 'source_crop': first['crop'],
                        'source_label': first['diagnosis'], 'country': first['country'], 'state': first['state'],
                        'label': mapped, 'group_id': GROUP, 'image': str(target), 'url': f'{base}/{filename}',
                        'reviews': len(reviews)})

    def fetch(record):
        target = Path(record['image'])
        download(record['url'], target)
        return {**record, 'sha256': sha256(target)}

    with ThreadPoolExecutor(max_workers=8) as workers:
        candidates = list(workers.map(fetch, targets))
    write_csv(directory / 'candidates.csv', candidates)
    atomic_json(directory / 'acquisition.json', {'source': SOURCE, 'revision': REVISION, 'license': 'CC BY 4.0',
                'annotations_sha256': sha256(annotations), 'source_photos': len(originals), 'downloaded': len(candidates),
                'counts': dict(Counter(row['label'] for row in candidates)),
                'provided_group': GROUP, 'role': 'Proposed training only, pending admission checks'})


def screen(study, regional):
    directory = study / 'intake/digigreen'
    protected, record = protection_catalog(regional)
    from prepare_blight_dataset import Photo, deduplicate, filter_protected, inspect

    fingerprint, count, external, raw, exact, paths, hashes, indexes = protected
    extra_hashes, extra_indexes = [], []
    prior = regional / 'model-field-improvement-v1/overlay.json'
    archived = read(prior)['members']
    for member in archived:
        item = Photo('CCMT', member['member_id'], member['url'], member['class_name'], member['source_label'],
                     'protected', member['group_id'], '', Path(member['image']).read_bytes())
        inspect(item)
        if item.reason or item.sha256 != member['sha256'] or item.pixel_hash != member['pixel_d4_sha256']:
            raise ValueError('A protected training-overlay photo changed')
        raw[item.sha256] = item.locator
        exact[item.pixel_hash] = item.locator
        extra_hashes.extend(item.perceptual)
        extra_indexes.extend([len(paths)] * len(item.perceptual))
        paths.append(item.locator)
    protected = (fingerprint, count, external, raw, exact, paths,
                 np.concatenate((hashes, np.asarray(extra_hashes, dtype=np.uint64))),
                 np.concatenate((indexes, np.asarray(extra_indexes, dtype=np.int64))))
    with (directory / 'candidates.csv').open(newline='') as stream:
        candidates = list(csv.DictReader(stream))
    checked = []
    for row in candidates:
        candidate = Photo(PUBLISHER, row['member_id'], row['url'], row['label'], row['source_label'],
                          'train', GROUP, '', Path(row['image']).read_bytes())
        inspect(candidate)
        if candidate.sha256 != row['sha256']:
            raise ValueError('A downloaded candidate changed before screening')
        candidate.content = b''
        checked.append(candidate)
    filter_protected(checked, protected)
    deduplicate(checked)
    audit = [{**row, 'pixel_d4_sha256': photo.pixel_hash, 'status': photo.reason or 'needs_visual_review',
              'match': photo.related, 'width': photo.width, 'height': photo.height}
             for row, photo in zip(candidates, checked, strict=True)]
    write_csv(directory / 'screen.csv', audit)
    atomic_json(directory / 'screen.json', {**record, 'ccmt_photo_count': len(archived),
                'previous_overlay_sha256': sha256(prior), 'partition': dict(Counter(row['status'] for row in audit)),
                'screen_sha256': sha256(directory / 'screen.csv')})


def freeze(study, regional):
    directory = study / 'intake/digigreen'
    if read(directory / 'screen.json')['screen_sha256'] != sha256(directory / 'screen.csv'):
        raise ValueError('The screened membership changed after the overlap audit')
    with (directory / 'visual_review.csv').open(newline='') as stream:
        decisions = {row['member_id']: row for row in csv.DictReader(stream)}
    with (directory / 'screen.csv').open(newline='') as stream:
        screened = list(csv.DictReader(stream))
    pending = {row['member_id'] for row in screened if row['status'] == 'needs_visual_review'}
    if set(decisions) != pending or any(row['decision'] not in {'include', 'quarantine'} or not row['reason'] for row in decisions.values()):
        raise ValueError('Every automatically screened candidate needs a recorded visual decision')
    release = regional / 'dataset/leafcheck_upstate_master_v2'
    class_map = read(release / 'class_to_idx.json')
    model_data = read(release / 'release.json')
    output = study / 'overlay.json'
    if output.exists():
        raise FileExistsError(output)
    packed = study / 'overlay.zip'
    temporary = packed.with_suffix('.part')
    members = []
    with ZipFile(temporary, 'w', ZIP_STORED) as archive:
        for row in screened:
            review = decisions.get(row['member_id'])
            if review is None or review['decision'] != 'include':
                continue
            image = Path(row['image'])
            if row['label'] not in class_map or sha256(image) != row['sha256']:
                raise ValueError('A selected candidate changed its label or bytes')
            slot = f"train/{row['label']}/{row['sha256']}.jpg"
            archive.write(image, slot)
            members.append({**row, 'class_name': row['label'], 'member': slot, 'status': 'included',
                            'visual_review': review['reason']})
    if not members:
        raise ValueError('No eligible photos to freeze')
    temporary.replace(packed)
    counts = Counter(row['class_name'] for row in members)
    atomic_json(output, {'created_utc': utc_now(), 'base_fingerprint': model_data['fingerprint'], 'source_split': 'train',
                'role': 'experimental training only', 'class_names': sorted(counts), 'counts': dict(counts),
                'archive': {'path': str(packed), 'sha256': sha256(packed)}, 'members': members,
                'source_sha256': sha256(directory / 'annotations.csv'), 'visual_review_sha256': sha256(directory / 'visual_review.csv'),
                'overlap_screen_sha256': sha256(directory / 'screen.csv'), 'cohort_policy': 'Single training-only publisher; no specimen IDs.'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('acquire', 'screen', 'freeze'))
    parser.add_argument('study', type=Path)
    parser.add_argument('regional', type=Path)
    args = parser.parse_args()
    if args.step == 'acquire':
        acquire(args.study)
    elif args.step == 'screen':
        screen(args.study, args.regional)
    else:
        freeze(args.study, args.regional)


if __name__ == '__main__':
    main()
