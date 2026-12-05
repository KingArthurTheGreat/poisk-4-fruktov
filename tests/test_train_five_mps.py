import json
from pathlib import Path

import pytest
import yaml

from scripts.train_five_mps import CLASSES, digest, validate_dataset


@pytest.fixture
def dataset(tmp_path):
    rows = []
    coverage = {}
    for part in ('train', 'val'):
        for cid in range(5):
            image = tmp_path / 'images' / part / f'{part}-{cid}.jpg'
            label = tmp_path / 'labels' / part / f'{part}-{cid}.txt'
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(f'image-{part}-{cid}'.encode())
            label.write_text(f'{cid} 0.500000 0.500000 0.200000 0.200000\n')
            coverage[image.name] = [cid]
            rows.append({'image': str(image), 'label': str(label), 'split': part,
                         'group': f'{part}-{cid}', 'pixel_sha256': f'{part}-{cid}',
                         'image_sha256': digest(image), 'label_sha256': digest(label),
                         'verified_classes': [cid], 'objects': 1})
    (tmp_path / 'data.yaml').write_text(yaml.safe_dump({'path': str(tmp_path),
        'train': 'images/train', 'val': 'images/val', 'names': CLASSES,
        'partial_labels': True}))
    (tmp_path / 'coverage.json').write_text(json.dumps(coverage))
    (tmp_path / 'split.json').write_text(json.dumps(rows))
    return tmp_path


def test_five_class_dataset_accepts_valid_partial_coverage(dataset):
    report = validate_dataset(dataset / 'data.yaml')
    assert report['splits']['train']['images'] == 5
    assert report['splits']['val']['covered_objects']['lemon'] == 1


def test_five_class_dataset_rejects_modified_label(dataset):
    (dataset / 'labels/train/train-0.txt').write_text('0 0.5 0.5 0.4 0.4\n')
    with pytest.raises(ValueError, match='хеш'):
        validate_dataset(dataset / 'data.yaml')


def test_five_class_dataset_rejects_cross_split_group(dataset):
    path = dataset / 'split.json'
    rows = json.loads(path.read_text())
    rows[5]['group'] = rows[0]['group']
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match='Утечка'):
        validate_dataset(dataset / 'data.yaml')
