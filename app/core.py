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

ROOT = Path(__file__).resolve().parents[1]
CLASSES = {1: "apple", 2: "banana", 3: "pear", 4: "orange"}
MAX_PIXELS = 25_000_000

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "storage" / ".ultralytics"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_config(path=None):
    config_path = Path(
        path or os.environ.get("FRUIT_CONFIG", ROOT / "configs/frozen.json")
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
        target_ids = {name: key for key, name in CLASSES.items()}
        self.mapping = {
            i: target_ids[name.lower()]
            for i, name in self.model.names.items()
            if name.lower() in target_ids
        }
        if set(self.mapping.values()) != set(CLASSES):
            raise ValueError("В модели нет четырёх целевых классов")
        self.lock = threading.Lock()

    def predict(self, image, threshold=None):
        config = self.config
        with self.lock:
            result = self.model.predict(
                image,
                conf=config["confidence"] if threshold is None else threshold,
                iou=config["nms_iou"],
                imgsz=config["imgsz"],
                device=config["device"],
                classes=list(self.mapping),
                max_det=300,
                augment=False,
                verbose=False,
            )[0]
        detections = []
        for box in result.boxes:
            class_id = self.mapping[int(box.cls.item())]
            bounds = (image.width, image.height) * 2
            bbox = [
                min(limit, max(0, v)) for v, limit in zip(box.xyxy[0].tolist(), bounds)
            ]
            detections.append(
                {
                    "class_id": class_id,
                    "label": CLASSES[class_id],
                    "confidence": float(box.conf.item()),
                    "bbox": bbox,
                }
            )
        return detections


def counts(detections):
    result = dict.fromkeys(CLASSES.values(), 0)
    for detection in detections:
        result[CLASSES[detection["class_id"]]] += 1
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
        "schema_version": 1,
        "id": scene_id,
        "filename": Path(name).name,
        "created_at": datetime.now(UTC).isoformat(),
        "width": image.width,
        "height": image.height,
        "image_url": f"/api/scenes/{scene_id}/image",
        "image_sha256": hashlib.sha256(png).hexdigest(),
        "detections": detections,
        "counts": counts(detections),
        "config": detector.config,
        "elapsed_seconds": round(time.perf_counter() - start, 3),
    }
    return scene, png
