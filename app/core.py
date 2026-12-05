"""Shared decoding, inference and scene storage for the local application."""

import hashlib
import io
import json
import os
import sqlite3
import threading
import time
import uuid
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image, ImageOps

from app.classes import BASE_CLASSES, SEVEN_CLASSES, classes_for

ROOT = Path(__file__).resolve().parents[1]
CLASSES = BASE_CLASSES
# Первые четыре ID закреплены конкурсным протоколом и уже записаны в истории.
APP_CLASSES = SEVEN_CLASSES
MAX_PIXELS = 25_000_000

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "storage" / ".ultralytics"))


def scene_classes(config):
    return classes_for(config)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# FRUIT_CONFIG позволяет проверить кандидата, не меняя настройки рабочего приложения.
def load_config(path=None):
    config_path = Path(
        path or os.environ.get("FRUIT_CONFIG", ROOT / "configs/app.json")
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    weights = ROOT / config["weights"]
    if not weights.is_file():
        raise ValueError(f"Файл весов отсутствует: {weights}")
    actual = sha(weights)
    if "sha256" in config and actual != config["sha256"]:
        raise ValueError("Хеш весов не совпадает с конфигурацией")
    if not (0 < config["confidence"] <= 1 and 0 < config["nms_iou"] <= 1):
        raise ValueError("Порог уверенности и NMS IoU должны быть в (0, 1]")
    config["sha256"] = actual
    return config


def decode(raw):
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise ValueError("Нужен JPEG или PNG")
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Максимум 25 мегапикселей")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Не удалось прочитать изображение JPEG/PNG") from exc


class Detector:
    def __init__(self, config=None):
        from ultralytics import YOLO

        self.config = config or load_config()
        self.model = YOLO(str(ROOT / self.config["weights"]))
        self.names = scene_classes(self.config) if not self.config.get("extra_fruits") else CLASSES
        target_ids = {name: key for key, name in self.names.items()}
        self.mapping = {
            i: target_ids[name.lower()]
            for i, name in self.model.names.items()
            if name.lower() in target_ids
        }
        if self.config.get("class_map"):
            self.mapping = {int(i): int(cid) for i, cid in self.config["class_map"].items()}
            if set(self.mapping) != set(self.model.names) or not set(self.mapping.values()) <= set(self.names):
                raise ValueError("Неверное соответствие классов весов")
        if set(self.mapping.values()) != set(self.names):
            raise ValueError("Классы модели не совпадают с конфигурацией")
        self.portions = None
        if spec := self.config.get("portions"):
            from app.portions import PortionEstimator

            for key in ("vision", "reference"):
                path = ROOT / spec[key]
                if not path.is_file() or sha(path) != spec[key + "_sha256"]:
                    raise ValueError(
                        f"Файл оценки долей отсутствует или изменён: {path.name}"
                    )
            self.portions = PortionEstimator(
                ROOT / spec["vision"], ROOT / spec["reference"]
            )
        self.recovery = None
        self.recovery_classes = set()
        if recovery := self.config.get("recovery"):
            if sha(ROOT / recovery["weights"]) != recovery["sha256"]:
                raise ValueError(
                    "Хеш дополнительных весов YOLO не совпадает с конфигурацией"
                )
            self.recovery = Detector(recovery)
            self.recovery_classes = set(recovery["classes"])
        self.extra = None
        if spec := self.config.get("extra_fruits"):
            from app.extra_fruits import ExtraFruitDetector

            if self.portions is None:
                raise ValueError("Для новых классов нужен визуальный энкодер SigLIP")
            for key in ("weights", "reference"):
                if sha(ROOT / spec[key]) != spec[key + "_sha256"]:
                    raise ValueError(f"Контрольная сумма не совпала: {spec[key]}")
            self.extra = ExtraFruitDetector(ROOT / spec["weights"], ROOT / spec["reference"], self.portions.vision)
        self.lock = threading.Lock()

    def _boxes(self, images, threshold, class_indices, image_size=None):
        config = self.config
        results = self.model.predict(
            images,
            conf=threshold,
            iou=config["nms_iou"],
            agnostic_nms=config.get("agnostic_nms", False),
            imgsz=image_size or config["imgsz"],
            device=config["device"],
            classes=class_indices,
            max_det=config.get("max_det", 300),
            augment=False,
            verbose=False,
        )
        return [
            self._convert_boxes(result, im)
            for result, im in zip(results, images, strict=True)
        ]

    # Здесь индексы из весов YOLO переводятся в общие ID классов приложения.
    def _convert_boxes(self, result, image):
        detections = []
        for box in result.boxes:
            class_id = self.mapping[int(box.cls.item())]
            bounds = (image.width, image.height) * 2
            bbox = [
                min(limit, max(0, v)) for v, limit in zip(box.xyxy[0].tolist(), bounds)
            ]
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            detections.append(
                {
                    "class_id": class_id,
                    "label": self.names[class_id],
                    "confidence": float(box.conf.item()),
                    "bbox": bbox,
                }
            )
        return detections

    def predict(self, image, threshold=None):
        threshold = self.config["confidence"] if threshold is None else threshold
        portion_config = self.config.get("portions", {})
        background_margin = portion_config.get("background_margin")
        with self.lock:
            (detections,) = self._boxes([image], threshold, list(self.mapping))
            from app.tiles import iou, refine

            present = {d["label"] for d in detections}
            names = set(self.config.get("tiled_classes", []))
            missing = (names | self.recovery_classes) - present
            hint = None
            scene_margin = portion_config.get("scene_background_margin")
            background_scene = False
            if self.portions and (missing or scene_margin is not None):
                class_id, contrast = self.portions.scene_evidence(image)
                hint = CLASSES.get(class_id)
                background_scene = scene_margin is not None and contrast > scene_margin
                if background_scene:
                    background_margin = 0.0
            # Груши на ветке иногда пропускает основной детектор. Подсказка по всей сцене решает, нужен ли второй проход.
            if self.recovery and hint in self.recovery_classes - present:
                recovered = [
                    d for d in self.recovery.predict(image) if d["label"] == hint
                ]
                if recovered:
                    detections = [
                        d
                        for d in detections
                        if not any(iou(d["bbox"], p["bbox"]) > 0.55 for p in recovered)
                    ]
                    detections.extend(
                        dict(d, detector_source="recovery_yolo") for d in recovered
                    )
                    present.add(hint)
            # На фрагменте связки отдельный банан занимает больше пикселей, чем на общем плане.
            if names and not background_scene:
                active = names.intersection(present | {hint})

                def predict_crops(crops, active, image_size=None):
                    indices = [
                        i for i, cid in self.mapping.items() if CLASSES[cid] in active
                    ]
                    return self._boxes(crops, min(threshold, 0.20), indices, image_size)

                detections = refine(image, detections, active, hint, predict_crops)
        if detections and self.portions:
            self.portions.estimate(image, detections, background_margin)
        if self.extra:
            with self.lock:
                self.extra.extend(image, detections, APP_CLASSES)
        return detections


# У старых записей нет поля fraction. В них каждая рамка обозначала один целый плод.
def counts(detections, classes=CLASSES):
    result = dict.fromkeys(classes.values(), 0)
    for detection in detections:
        result[classes[detection["class_id"]]] += detection.get("fraction", 1)
    return result


class Store:
    def __init__(self, path=None):
        self.path = Path(
            path or os.environ.get("FRUIT_DB", ROOT / "storage/scenes.sqlite3")
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.db() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS scenes (id TEXT PRIMARY KEY, payload TEXT NOT NULL, image BLOB NOT NULL)"
            )

    @contextmanager
    def db(self):
        with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            yield db

    def save(self, scene, image):
        with self.db() as db:
            db.execute(
                "INSERT OR IGNORE INTO scenes VALUES (?,?,?)",
                (scene["id"], json.dumps(scene, ensure_ascii=False), image),
            )

    def all(self):
        with self.db() as db:
            return [
                json.loads(row[0])
                for row in db.execute("SELECT payload FROM scenes ORDER BY rowid DESC")
            ]

    def get(self, scene_id):
        with self.db() as db:
            row = db.execute(
                "SELECT payload,image FROM scenes WHERE id=?", (scene_id,)
            ).fetchone()
        if row is None:
            raise KeyError(scene_id)
        return json.loads(row[0]), row[1]


def analyze(raw, name, detector):
    start = time.perf_counter()
    image = decode(raw)
    detections = detector.predict(image)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    png = buffer.getvalue()
    scene_id = str(uuid.uuid4())
    scene = {
        "schema_version": 2,
        "id": scene_id,
        "filename": Path(name).name,
        "created_at": datetime.now(UTC).isoformat(),
        "width": image.width,
        "height": image.height,
        "image_url": f"/api/scenes/{scene_id}/image",
        "image_sha256": hashlib.sha256(png).hexdigest(),
        "detections": detections,
        "counts": counts(detections, scene_classes(detector.config)),
        "config": detector.config,
        "elapsed_seconds": round(time.perf_counter() - start, 3),
    }
    update_mass(scene)
    return scene, png


def update_mass(scene):
    averages = scene["config"].get("average_mass_g")
    if averages:
        masses = {label: count * averages[label] for label, count in scene["counts"].items()}
        scene["estimated_mass_g"] = sum(masses.values())
        if reference := scene["config"].get("nutrition_per_100g"):
            scene["estimated_nutrition"] = {
                nutrient: round(sum(grams * reference[label][nutrient] / 100
                                    for label, grams in masses.items()), 4)
                for nutrient in ("kcal", "protein_g", "fat_g", "carbs_g")
            }
