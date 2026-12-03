"""Seal reviewed, disjoint training sources for a matched regional study."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from PIL import Image, ImageOps

from leafcheck.common import atomic_json, sha256, utc_now, write_csv
from leafcheck.regional_refine import read
from scripts.prepare_final_dataset import perceptual_hashes


def prepared_rows(review_path, screen_path, source_name):
    with review_path.open(newline='') as stream:
        recorded = list(csv.DictReader(stream))
    decisions = {row['source_locator']: row for row in recorded}
    with screen_path.open(newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['status'] == 'needs_visual_review']
    if len(recorded) != len(decisions) or {row['source_locator'] for row in rows} != set(decisions):
        raise ValueError('The visual dispositions must correspond exactly to screened originals')
    for row in rows:
        verdict = decisions[row['source_locator']]
        if not verdict['reason'] or verdict['decision'] not in {'include', 'quarantine'}:
            raise ValueError('Expected a documented disposition for every original')
        if verdict['decision'] == 'include':
            if row['license'] != 'CC BY 4.0':
                raise ValueError('Recheck reuse conditions before sealing the overlay')
            yield {**row, 'source_name': source_name, 'organ': 'leaf', 'status': 'included', 'review_reason': verdict['reason']}


def frame_hashes(path):
    with Image.open(path) as original:
        original.seek(0)
        return perceptual_hashes(ImageOps.exif_transpose(original))


def reject_visual_overlap(protected, earlier, review):
    comparison = [(row['group_id'], row['sha256'], frame_hashes(row['path'])) for row in protected]
    admitted = []
    exclusions = []
    for row in [*earlier, *review]:
        image_hash = frame_hashes(row['image'])
        matches = [(label, checksum) for label, checksum, signature in comparison if label != row['group_id']
                   and any((left ^ right).bit_count() <= 4 for left in image_hash for right in signature)]
        if matches:
            if row['source_name'] == 'Digital Green':
                raise ValueError('A protected photo overlaps the existing Digital Green overlay')
            exclusions.extend({'sha256': row['sha256'], 'matched_sha256': checksum, 'matched_group': label}
                              for label, checksum in matches)
            continue
        admitted.append(row)
        comparison.append((row['group_id'], row['sha256'], image_hash))
    return admitted, exclusions


def seal(output, wide, prior, dev):
    anchor_manifest = read(prior)
    if sha256(Path(anchor_manifest['archive']['path'])) != anchor_manifest['archive']['sha256']:
        raise ValueError('Previous overlay archive changed')
    validation = read(dev / 'freeze.json')
    if sha256(dev / 'manifest.csv') != validation['manifest_sha256']:
        raise ValueError('Development membership changed')
    with (dev / 'manifest.csv').open(newline='') as stream:
        protected = list(csv.DictReader(stream))
    raw = {row['sha256'] for row in protected}
    pixels = {row['pixel_d4_sha256'] for row in protected}
    groups = {row['group_id'] for row in protected}
    sources = [('ranveer', 'overlap_review.csv', 'Bhosale and Ugale'),
               ('makeni', 'first_frame_overlap.csv', 'University of Makeni')]
    earlier = [{**row, 'source_name': 'Digital Green', 'organ': 'leaf or visible plant tissue'} for row in anchor_manifest['members']]
    review_rows = []
    input_review = {'digital_green_overlay': sha256(prior), 'field_development_freeze': sha256(dev / 'freeze.json')}
    for subdirectory, screening, attribution in sources:
        directory = wide / subdirectory
        review, screen = directory / 'visual_review.csv', directory / screening
        review_rows.extend(prepared_rows(review, screen, attribution))
        input_review[subdirectory] = {'review_sha256': sha256(review), 'screen_sha256': sha256(screen)}
    members, exclusions = reject_visual_overlap(protected, earlier, review_rows)
    if len({row['source_name'] for row in members}) < 2:
        raise ValueError('A multisource overlay needs at least two admitted publishers')
    if (output / 'overlay.json').exists():
        raise FileExistsError(output / 'overlay.json')
    output.mkdir(parents=True, exist_ok=True)
    exclusion_path = output / 'cross_publisher_visual_exclusions.csv'
    write_csv(exclusion_path, exclusions, ['sha256', 'matched_sha256', 'matched_group'])
    temporary = output / 'overlay.zip.part'
    with ZipFile(temporary, 'w', ZIP_STORED) as archive:
        for row in members:
            item = Path(row['image'])
            if row['group_id'] in groups or row['sha256'] in raw or row['pixel_d4_sha256'] in pixels:
                raise ValueError('A training original overlaps field development or another admitted image')
            if sha256(item) != row['sha256']:
                raise ValueError(f'Source image changed: {item.name}')
            raw.add(row['sha256'])
            pixels.add(row['pixel_d4_sha256'])
            row['member'] = f"train/{row['class_name']}/{row['sha256']}.jpg"
            archive.write(item, row['member'])
    packed = output / 'overlay.zip'
    temporary.replace(packed)
    counts = Counter(row['class_name'] for row in members)
    atomic_json(output / 'overlay.json', {'created_utc': utc_now(), 'base_fingerprint': anchor_manifest['base_fingerprint'],
                'source_split': 'train', 'role': 'experimental training only', 'class_names': sorted(counts),
                'counts': dict(counts), 'by_publisher': dict(Counter(row['source_name'] for row in members)),
                'cross_publisher_visual_radius': 4, 'cross_publisher_visual_exclusions_sha256': sha256(exclusion_path),
                'screen_inputs': input_review, 'archive': {'path': str(packed.resolve()), 'sha256': sha256(packed)}, 'members': members})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('intake', type=Path)
    parser.add_argument('previous_overlay', type=Path)
    parser.add_argument('field_development', type=Path)
    args = parser.parse_args()
    seal(args.output, args.intake, args.previous_overlay, args.field_development)
