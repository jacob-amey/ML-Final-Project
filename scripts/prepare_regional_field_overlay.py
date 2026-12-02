"""Stage and screen original, condition-labelled photos for a regional training overlay."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_STORED

from leafcheck.common import ROOT, atomic_json, sha256, utc_now, write_csv
from leafcheck.regional_refine import read

CCMT = 'https://data.mendeley.com/datasets/bwh3zbpkpv/1'
CATALOGS = {'ccmthealthy': 'tomato__healthy', 'ccmtseptoria': 'tomato__septoria_leaf_spot', 'ccmtcorn': 'corn__healthy'}


def stage_ccmt(study):
    source = study / 'intake'
    candidates = []
    for catalog, label in CATALOGS.items():
        records = [record for record in read(source / f'{catalog}.json') if record['filename'].lower().endswith(('.jpg', '.jpeg'))]
        ordered = sorted(records, key=lambda entry: hashlib.sha256(f"regional-field-v1:{entry['id']}".encode()).digest())
        for record in ordered[:(56 if catalog == 'ccmtcorn' else 112)]:
            detail = record['content_details']
            candidates.append({'source': 'CCMT', 'source_page': CCMT, 'license': 'CC BY 4.0',
                               'member_id': record['id'], 'source_label': record['filename'], 'group_id': 'CCMT:publisher',
                               'label': label, 'image': str(source / 'ccmt' / f"{record['id']}.jpg"),
                               'sha256': detail['sha256_hash'], 'url': detail['download_url']})
    (source / 'ccmt').mkdir(exist_ok=True)
    write_csv(source / 'ccmt_sample.csv', candidates)

    def download(record):
        target = Path(record['image'])
        if not target.is_file() or sha256(target) != record['sha256']:
            partial = target.with_suffix('.part')
            response = subprocess.run(['curl', '--fail', '--silent', '--location', '--max-time', '24', '--retry', '1',
                                       '--output', str(partial), record['url']], capture_output=True)
            if response.returncode or not partial.is_file() or sha256(partial) != record['sha256']:
                return {**record, 'status': 'download_or_hash_failed'}
            partial.replace(target)
        return {**record, 'status': 'downloaded'}

    with ThreadPoolExecutor(max_workers=14) as workers:
        rows = list(workers.map(download, candidates))
    print('CCMT original downloads', dict(Counter(row['status'] for row in rows)), flush=True)
    return rows


def protection_catalog(regional):
    sys.path[:0] = [str(ROOT / 'scripts'), str(regional / 'tools')]
    from build_combined_dataset import add_protected
    from build_upstate_v2 import extend_protection
    from prepare_blight_dataset import protected_hashes, DISTANCE
    from prepare_final_dataset import perceptual_hashes
    dset = regional / 'dataset/leafcheck_upstate_master_v2'
    # Add the earlier regional confirmation photos to the existing master and processed-holdout inventory.
    protection, projects, missing = add_protected(ROOT, protected_hashes(), perceptual_hashes)
    protection, regional_count = extend_protection(ROOT, dset, protection, perceptual_hashes)
    from PIL import Image, ImageOps
    import csv
    import numpy as np
    fp, n, old_external, raw, exact, locators, hashes, offsets = protection
    new_hashes, new_indexes, external_count = [], [], 0
    for path in (regional / 'model-refinement-v1/field', regional / 'model-optimization-v1/field'):
        with (path / 'manifest.csv').open(newline='') as stream:
            for old in csv.DictReader(stream):
                if old['status'] != 'included':
                    continue
                image_path = path / old['path']
                if sha256(image_path) != old['sha256']:
                    raise ValueError(f'Previously scored field image changed: {image_path}')
                locator = f"{path.parent.name}:{old['path']}"
                raw[old['sha256']] = locator
                exact[old['pixel_d4_sha256']] = locator
                with Image.open(image_path) as source:
                    values = perceptual_hashes(ImageOps.exif_transpose(source).convert('RGB'))
                new_hashes.extend(values)
                new_indexes.extend([len(locators)] * len(values))
                locators.append(locator)
                external_count += 1
    protection = (fp, n, old_external, raw, exact, locators,
                 np.concatenate((hashes, np.asarray(new_hashes, dtype=np.uint64))),
                 np.concatenate((offsets, np.asarray(new_indexes, dtype=np.int64))))
    return protection, {'project_protected_counts': projects, 'missing_historical_visuals': missing,
                        'regional_additional': regional_count, 'visual_radius': DISTANCE,
                        'external_protected': external_count}


def build(study, regional):
    output = study / 'overlay.json'
    if output.exists():
        result = read(output)
        if sha256(Path(result['archive']['path'])) != result['archive']['sha256']:
            raise ValueError('Previously frozen overlay archive changed')
        return
    protection, review = protection_catalog(regional)
    from prepare_blight_dataset import Photo, deduplicate, filter_protected, inspect
    rows = stage_ccmt(study)
    optional = study / 'intake/verified_additional_sources.json'
    if optional.is_file():
        rows.extend(read(optional))
    images = [row for row in rows if row['status'] == 'downloaded']
    photos = []
    for row in images:
        content = Path(row['image']).read_bytes()
        photo = Photo(row['source'], row['member_id'], row['source_page'], row['label'], row['source_label'],
                      'train', row['group_id'], '', content)
        inspect(photo)
        if photo.sha256 != row['sha256']:
            raise ValueError(f"Downloaded image changed: {row['member_id']}")
        photo.content = b''
        photos.append(photo)
    filter_protected(photos, protection)
    deduplicate(photos)
    accepted = []
    rejected = [row for row in rows if row['status'] != 'downloaded']
    with ZipFile(study / 'overlay.zip', 'w', ZIP_STORED) as archive:
        for row, photo in zip(images, photos, strict=True):
            if photo.reason:
                rejected.append({**row, 'status': photo.reason, 'match': photo.related})
                continue
            member = f"train/{row['label']}/{row['sha256']}.jpg"
            archive.write(row['image'], member)
            accepted.append({**row, 'class_name': row['label'], 'member': member, 'pixel_d4_sha256': photo.pixel_hash,
                             'status': 'included', 'match': ''})
    audit = accepted + rejected
    write_csv(study / 'overlay_audit.csv', audit, fields=list(dict.fromkeys(key for row in audit for key in row)))
    counts = Counter(row['class_name'] for row in accepted)
    if min(counts.get(label, 0) for label in CATALOGS.values()) < 12:
        raise ValueError(f'Insufficient certified captures for the registered training study: {counts}')
    dataset = regional / 'dataset/leafcheck_upstate_master_v2/release.json'
    atomic_json(output, {'created_utc': utc_now(), 'base_fingerprint': read(dataset)['fingerprint'],
                'source_split': 'train', 'role': 'experimental training only', 'class_names': sorted(counts), 'counts': dict(counts),
                'archive': {'path': str(study / 'overlay.zip'), 'sha256': sha256(study / 'overlay.zip')}, 'members': accepted,
                'review': {**review,
                           'limitations': 'CCMT publisher labels are inherited. The publisher is a single training group. No data from these publishers is eligible for independent confirmation.'}})
    print('Accepted training overlay', dict(counts), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('regional', type=Path)
    options = parser.parse_args()
    build(options.study, options.regional)
