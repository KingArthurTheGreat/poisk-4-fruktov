"""Audit the manifest and materialize an immutable YOLO train/val split."""

import hashlib
import json
import math
import tempfile
from pathlib import Path

from app.classes import PRODUCE_CLASSES
from app.core import APP_CLASSES, CLASSES, decode, sha


def read_labels(path, num_classes=4):
    boxes = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            class_token, *coords = line.split()
            class_id = int(class_token)
            x, y, w, h = map(float, coords)
            if class_id not in range(num_classes) or not all(
                math.isfinite(v) for v in (x, y, w, h)
            ):
                raise ValueError
            if (
                min(w, h) <= 0
                or min(x - w / 2, y - h / 2) < -1e-6
                or max(x + w / 2, y + h / 2) > 1 + 1e-6
            ):
                raise ValueError
        except ValueError as exc:
            raise ValueError(
                f"{path}, строка {line_no}: неверная YOLO-разметка"
            ) from exc
        boxes.append((class_id, x, y, w, h))
    return boxes


def empty_stats(classes=CLASSES):
    return {
        "photos": 0,
        "positive": 0,
        "negative": 0,
        "objects": dict.fromkeys(classes.values(), 0),
    }


def inspect_manifest(manifest, seven=False, produce=False):
    classes = PRODUCE_CLASSES if produce else APP_CLASSES if seven else CLASSES
    path = Path(manifest).resolve()
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise TypeError("Манифест должен содержать JSON-массив")
    stats = {split: empty_stats(classes) for split in ("train", "val", "total")}
    errors, prepared = [], []
    groups, pixels_seen = {}, set()
    for index, row in enumerate(entries, 1):
        try:
            split = row["split"]
            group = row["group"].strip()
            source, eligible = row["source"], row["eligible"]
            if split not in ("train", "val") or not group:
                raise ValueError("Нужны split train/val и непустая group")
            if source not in ("own", "external") or type(eligible) is not bool:
                raise ValueError("Нужны source own/external и логическое поле eligible")
            if source == "external" and eligible:
                raise ValueError("Внешний кадр помечен как зачётный")
            # Снимки одной сцены могут отличаться ракурсом. Вся группа должна остаться по одну сторону разбиения.
            if groups.setdefault(group, split) != split:
                errors.append("Утечка группы " + group)
            image_path, label_path = (
                path.parent / row[key] for key in ("image", "label")
            )
            raw = image_path.read_bytes()
            image = decode(raw)
            labels = read_labels(label_path, len(classes))
            if "fractions" in row:
                parts = row["fractions"]
                if (
                    not isinstance(parts, list)
                    or len(parts) != len(labels)
                    or any(
                        type(v) not in (int, float) or v not in (0.25, 0.5, 0.75, 1)
                        for v in parts
                    )
                ):
                    raise ValueError(
                        "Для каждой рамки нужна доля 0.25, 0.5, 0.75 или 1"
                    )
            # Имя и байты файла могут измениться после пересохранения. Здесь сравниваем декодированные пиксели.
            pixel_key = (image.size, hashlib.sha256(image.tobytes()).digest())
            if pixel_key in pixels_seen:
                errors.append(f"Дубликат изображения {row['image']}")
            pixels_seen.add(pixel_key)
            counted = (split == "train" or source == "own") if seven else source == "own" and eligible
            if counted:
                for bucket in [stats[split], stats["total"]]:
                    bucket["photos"] += 1
                    bucket["positive"] += bool(labels)
                    bucket["negative"] += not labels
                    for class_id, *_ in labels:
                        bucket["objects"][classes[class_id + 1]] += 1
            if split == "train" or counted:
                prepared.append(
                    (
                        row,
                        image_path,
                        label_path,
                        hashlib.sha256(raw).hexdigest(),
                        sha(label_path),
                    )
                )
        except (AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
            errors.append(f"Строка {index}: {exc}")
    for split, photos, negatives, objects in [
        ("train", 150, 30, 40),
        ("val", 50, 10, 15),
        ("total", 200, 40, 60),
    ]:
        s = stats[split]
        if seven or produce:
            # Для собственного расширения проверяем покрытие классов в обеих частях.
            if split != "total":
                missing = [label for label, count in s["objects"].items() if not count]
                if missing:
                    errors.append(f"{split}: отсутствуют размеченные классы " + ", ".join(missing))
            continue
        short = [
            f"{key} {s[key]}/{minimum}"
            for key, minimum in [("photos", photos), ("negative", negatives)]
            if s[key] < minimum
        ]
        short.extend(
            f"{label} {count}/{objects}"
            for label, count in s["objects"].items()
            if count < objects
        )
        if split == "total" and s["positive"] < 160:
            short.append(f"positive {s['positive']}/160")
        if short:
            errors.append(f"Квоты {split}: " + ", ".join(short))
    digest = hashlib.sha256(
        json.dumps(
            [(row, ih, lh) for row, _, _, ih, lh in prepared],
            sort_keys=True,
            ensure_ascii=False,
        ).encode()
    ).hexdigest()
    return {
        "total": stats.pop("total"),
        "splits": stats,
        "errors": errors,
        "passed": not errors,
        "names": list(classes.values()),
        "manifest_sha256": sha(path),
        "dataset_sha256": digest,
    }, prepared


def inventory(folder):
    files = sorted(
        path
        for path in folder.rglob("*")
        if path.is_file()
        and path.suffix not in (".cache",)
        and path.name != "provenance.json"
    )
    return {path.relative_to(folder).as_posix(): sha(path) for path in files}


def prepare(rows, report, destination):
    if not report["passed"]:
        raise ValueError("Проверка данных не пройдена")
    target = Path(destination).resolve()
    marker = target / "provenance.json"
    if marker.is_file():
        saved = json.loads(marker.read_text())
        if saved.get("names", list(CLASSES.values())) == report["names"] and saved["dataset_sha256"] == report["dataset_sha256"] and saved[
            "files"
        ] == inventory(target):
            return target / "data.yaml"
        raise ValueError(
            "Подготовленная выборка изменилась. Укажите новый каталог --output/--data"
        )
    if target.exists() and any(target.iterdir()):
        raise ValueError("Нужен пустой каталог подготовки")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "dataset"
        for row, image, label, image_hash, label_hash in rows:
            split = row["split"]
            image_out = stage / "images" / split / (image_hash + ".png")
            label_out = stage / "labels" / split / (image_hash + ".txt")
            image_out.parent.mkdir(parents=True, exist_ok=True)
            label_out.parent.mkdir(parents=True, exist_ok=True)
            raw = image.read_bytes()
            text = label.read_bytes()
            if (
                hashlib.sha256(raw).hexdigest() != image_hash
                or hashlib.sha256(text).hexdigest() != label_hash
            ):
                raise ValueError("Исходные данные изменились во время подготовки")
            decode(raw).save(image_out)
            label_out.write_bytes(text)
        spec = {
            "path": str(target),
            "train": "images/train",
            "val": "images/val",
            "names": report["names"],
        }
        (stage / "data.yaml").write_text(json.dumps(spec, indent=2))
        (stage / "provenance.json").write_text(
            json.dumps(
                {"dataset_sha256": report["dataset_sha256"], "names": report["names"], "files": inventory(stage)},
                indent=2,
            )
        )
        # Готовый каталог появляется только после записи всех пар и сведений об их происхождении.
        stage.replace(target)
    return target / "data.yaml"


def validate(path, prepared=None):
    report, rows = inspect_manifest(path)
    if prepared and report["passed"]:
        prepare(rows, report, prepared)
    return report
