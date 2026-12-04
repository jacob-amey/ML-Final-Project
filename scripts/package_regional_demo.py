"""Build a versioned Regional-only demo from committed source and verified weights."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from leafcheck.common import atomic_json, sha256


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / 'leafcheck-demo'
APP_FILES = (
    'Launch LeafCheck.command', 'requirements-lock.txt',
    'backend/cnn.py', 'backend/final_model.py', 'backend/models.py', 'backend/server.py',
    'web/index.html', 'web/styles.css', 'web/app.js', 'web/assets/leaf.svg',
)
DEMO_FIXTURES = {
    'rice-brown-spot-correct.jpg': 'ce06798bddc1abf61d699a3158b6473ea9b7851af21210e4487ed7e57923c358',
    'cucumber-healthy-wrong-crop.jpg': '64980e687233a3c790ef3400d479deb91e78accde3f3aae9434734afbd7e0822',
}


def package(artifact, expected, output, fixtures):
    sys.path.insert(0, str(DEMO / 'backend'))
    from models import RegionalCNN

    model = RegionalCNN(artifact, expected)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    app_paths = {f'leafcheck-demo/{name}' for name in APP_FILES} | {'docs/regional_delivery.md'}
    dirty = subprocess.check_output(['git', 'status', '--porcelain', '--', *sorted(app_paths)], cwd=ROOT, text=True)
    if dirty:
        raise ValueError('Commit the reviewed Regional app and guide before packaging.')
    manifest = json.loads((artifact / 'artifact.json').read_text())
    files = {f'models/regional/{name}': artifact / name for name in manifest['files']}
    files.update({f'models/regional/{name}': artifact / name for name in ('artifact.json', 'freeze.json')})
    files.update({name: DEMO / name for name in APP_FILES})
    files['README.md'] = ROOT / 'docs/regional_delivery.md'
    for name, checksum in DEMO_FIXTURES.items():
        path = fixtures / name
        if sha256(path) != checksum:
            raise ValueError(f'Regional demo fixture differs from its attribution record: {name}')
        files[f'demo-fixtures/{name}'] = path
    hashes = {name: sha256(path) for name, path in files.items()}
    pin = {'checkpoint_sha256': expected, 'source_revision': revision,
           'dataset_fingerprint': model.metadata['dataset_fingerprint'],
           'inference_policy': model.metadata['regional_inference_policy']}
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or output.with_suffix('.json').exists():
        raise FileExistsError('Use a fresh filename for this Regional release.')
    with TemporaryDirectory(dir=output.parent, prefix='.regional-package-') as temporary:
        root = Path(temporary)
        atomic_json(root / 'regional_model.json', pin)
        hashes['models/regional_model.json'] = sha256(root / 'regional_model.json')
        staged = root / 'package.zip'
        with ZipFile(staged, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for name, path in sorted(files.items()):
                archive.write(path, f'LeafCheck Regional/{name}')
            archive.write(root / 'regional_model.json', 'LeafCheck Regional/models/regional_model.json')
            archive.writestr('LeafCheck Regional/PACKAGE_MANIFEST.json', json.dumps(hashes, indent=2))
        staged.rename(output)
    atomic_json(output.with_suffix('.json'), {**pin, 'archive_sha256': sha256(output), 'manifest_entries': len(hashes)})
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact', type=Path, required=True)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fixtures', type=Path, required=True, help='Verified Regional field upload fixture directory.')
    args = parser.parse_args()
    package(args.artifact.resolve(), args.checkpoint_sha256, args.output.resolve(), args.fixtures.resolve())
