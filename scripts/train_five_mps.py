"""Validate and train the five-class partial-label dataset on Apple Silicon."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / 'work/prepared-five-class/data.yaml'
DEFAULT_WEIGHTS = ROOT / 'models/fruit7.pt'
CLASSES = ['apple', 'banana', 'pear', 'orange', 'lemon']


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def validate_dataset(spec_path: Path) -> dict:
    """Check actual files, class IDs, split integrity and partial-coverage metadata."""
    spec_path = spec_path.resolve()
    base = spec_path.parent
    spec = yaml.safe_load(spec_path.read_text())
    if spec.get('names') != CLASSES or spec.get('partial_labels') is not True:
        raise ValueError('Ожидаются пять классов в нужном порядке и partial_labels: true')
    if Path(spec.get('path', '')).resolve() != base:
        raise ValueError('Путь в data.yaml не совпадает с расположением набора')
    if spec.get('train') != 'images/train' or spec.get('val') != 'images/val':
        raise ValueError('Неожиданные пути разделов train/val')
    coverage_path = base / 'coverage.json'
    split_path = base / 'split.json'
    coverage = json.loads(coverage_path.read_text())
    rows = json.loads(split_path.read_text())
    if not isinstance(coverage, dict) or not isinstance(rows, list) or not rows:
        raise ValueError('Пустые или некорректные данные о разбиении')
    stats = {part: {'images': 0, 'objects': dict.fromkeys(CLASSES, 0),
                    'covered_images': dict.fromkeys(CLASSES, 0),
                    'covered_objects': dict.fromkeys(CLASSES, 0)} for part in ('train', 'val')}
    seen_names, seen_paths, group_splits, pixel_splits = set(), set(), {}, {}
    for row in rows:
        part = row.get('split')
        if part not in stats:
            raise ValueError('Некорректный раздел')
        image, label = Path(row['image']), Path(row['label'])
        if image.parent != base / 'images' / part or label != base / 'labels' / part / (image.stem + '.txt'):
            raise ValueError(f'Некорректные пути пары {image.name}')
        if image.name in seen_names or image in seen_paths:
            raise ValueError(f'Повтор изображения {image.name}')
        seen_names.add(image.name); seen_paths.add(image)
        group, pixel = row.get('group'), row.get('pixel_sha256')
        if not group or not pixel:
            raise ValueError(f'Нет группы или хеша пикселей: {image.name}')
        for key, mapping in ((group, group_splits), (pixel, pixel_splits)):
            if key in mapping and mapping[key] != part:
                raise ValueError(f'Утечка между train и val: {image.name}')
            mapping[key] = part
        if not image.is_file() or not label.is_file():
            raise ValueError(f'Не найдена пара для {image.name}')
        if digest(image) != row['image_sha256'] or digest(label) != row['label_sha256']:
            raise ValueError(f'Изменился хеш пары {image.name}')
        covered = coverage.get(image.name)
        if (not isinstance(covered, list) or any(type(c) is not int or c not in range(5) for c in covered)
                or len(set(covered)) != len(covered) or sorted(covered) != sorted(row['verified_classes'])):
            raise ValueError(f'Некорректное покрытие {image.name}')
        for c in covered:
            stats[part]['covered_images'][CLASSES[c]] += 1
        lines = label.read_text().splitlines()
        if len(lines) != row['objects']:
            raise ValueError(f'Не совпадает число объектов {image.name}')
        for line in lines:
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(f'Неверная строка YOLO: {label.name}')
            try:
                cid = int(fields[0]); x, y, w, h = map(float, fields[1:])
            except ValueError as exc:
                raise ValueError(f'Неверная строка YOLO: {label.name}') from exc
            if (cid not in range(5) or not all(math.isfinite(v) for v in (x, y, w, h))
                    or w <= 0 or h <= 0 or min(x-w/2, y-h/2) < -1e-6
                    or max(x+w/2, y+h/2) > 1+1e-6):
                raise ValueError(f'Некорректная рамка: {label.name}')
            stats[part]['objects'][CLASSES[cid]] += 1
            if cid in covered:
                stats[part]['covered_objects'][CLASSES[cid]] += 1
        stats[part]['images'] += 1
    if set(coverage) != seen_names:
        raise ValueError('coverage.json не соответствует списку изображений')
    for part in ('train', 'val'):
        actual = set((base / 'images' / part).iterdir())
        expected = {p for p in seen_paths if p.parent == base / 'images' / part}
        if actual != expected:
            raise ValueError(f'Лишние или отсутствующие изображения в {part}')
        missing = [c for c in CLASSES if not stats[part]['covered_objects'][c]]
        if missing:
            raise ValueError(f'{part}: нет проверенных объектов: {", ".join(missing)}')
    return {'dataset': str(spec_path), 'data_yaml_sha256': digest(spec_path),
            'split_sha256': digest(split_path), 'coverage_sha256': digest(coverage_path),
            'splits': stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--imgsz', type=int, default=416)
    parser.add_argument('--hours', type=float, default=None)
    parser.add_argument('--check-only', action='store_true', help='Проверить файлы и конфигурацию без обучения')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or args.imgsz < 32 or (args.hours is not None and args.hours <= 0):
        parser.error('Параметры обучения должны быть положительными')
    report = validate_dataset(args.data)
    weights = args.weights.resolve()
    if not weights.is_file():
        raise ValueError('Начальные веса не найдены')
    from ultralytics import YOLO
    initial = YOLO(str(weights))
    names = initial.names
    if [names[i] for i in range(5)] != CLASSES:
        raise ValueError('Первые пять классов начальной модели не совпадают с датасетом')
    report.update(initial_weights=str(weights), initial_weights_sha256=digest(weights),
                  initial_classes=[names[i] for i in range(len(names))],
                  note='При изменении числа классов Ultralytics переносит совместимые веса; несовместимые слои классификации инициализируются заново.')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if args.check_only:
        return
    import torch
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS недоступен')
    from app.partial_labels import PartialTrainer
    initial.train(data=str(args.data.resolve()), project=str(ROOT / 'runs'), name='five-class-partial',
                  exist_ok=False, epochs=args.epochs, time=args.hours, imgsz=args.imgsz,
                  batch=args.batch, device='mps', workers=0, amp=False, freeze=10,
                  optimizer='AdamW', lr0=0.0001, warmup_epochs=1, warmup_bias_lr=0.0001,
                  mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0, degrees=0.0,
                  scale=0.2, max_det=1000, trainer=PartialTrainer, close_mosaic=2,
                  seed=42, deterministic=True, cache=False, patience=5, plots=False)
    destination = Path(initial.trainer.save_dir)
    (destination / 'provenance.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print('Результат сохранён:', destination, flush=True)


if __name__ == '__main__':
    main()
