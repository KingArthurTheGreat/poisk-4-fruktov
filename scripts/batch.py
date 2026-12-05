"""Run frozen inference once; CSV and JSON share the same in-memory records."""

import csv
import hashlib
import io
import json
import os
import platform
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from app.core import ROOT, Detector, counts, decode, load_config, scene_classes, sha
from app.photo_files import marked_image

FIELDS = [
    "photo_id",
    "status",
    "error",
    "class_id",
    "label",
    "x1",
    "y1",
    "x2",
    "y2",
    "confidence",
]


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", newline="", delete=False
    ) as handle:
        handle.write(text)
    # Публикуем файл после полной записи, чтобы читателю не достался оборванный CSV или JSON.
    os.replace(handle.name, path)


def write(path, value):
    atomic_text(
        path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def hardware():
    chip = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        chip = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    import psutil

    return {
        "system": platform.platform(),
        "cpu": chip,
        "ram_gib": round(psutil.virtual_memory().total / 2**30, 1),
    }


def batch(folder, output, config, expect=None):
    folder, out = Path(folder).resolve(), Path(output).resolve()
    if (
        not folder.is_dir()
        or out.suffix.lower() != ".csv"
        or out.is_relative_to(folder)
    ):
        raise ValueError("Укажите папку снимков и выходной .csv вне этой папки")
    files = sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not files or (expect is not None and len(files) != expect):
        raise ValueError(
            f"В папке JPEG/PNG: {len(files)}. Ожидалось: {expect or 'хотя бы одно фото'}"
        )
    frozen = json.loads(Path(config).read_text())
    if not frozen.get("sha256") or not frozen.get("frozen_at"):
        raise ValueError("Сначала зафиксируйте веса и обработку командой freeze")
    detector = Detector(load_config(config))
    records = []
    destination = Path(
        os.environ.get("FRUIT_BATCH_PHOTOS", ROOT / "photo-examples/batch")
    )
    # Папка с фотографиями привязана к файлу выгрузки и настройкам конкретного прогона.
    group = hashlib.sha256((str(out) + sha(config)).encode()).hexdigest()[:12]
    pairs = destination / group
    pairs.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    for path in files:
        row = {
            "photo_id": path.relative_to(folder).as_posix(),
            "status": "ok",
            "error": "",
            "input_sha256": None,
            "detections": None,
            "counts": None,
        }
        try:
            raw = path.read_bytes()
            row["input_sha256"] = hashlib.sha256(raw).hexdigest()
            image = decode(raw)
        except (OSError, ValueError) as exc:
            row.update(status="read_error", error=str(exc))
        else:
            row.update(width=image.width, height=image.height)
            try:
                row["detections"] = detector.predict(image)
                row["counts"] = counts(row["detections"], scene_classes(detector.config))
                relative = path.relative_to(folder)
                raw_path = pairs / "raw" / relative
                marked_path = (
                    pairs / "marked" / relative.with_name(relative.name + ".jpg")
                )
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                marked_path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=pairs) as temp:
                    source_copy, overlay = Path(temp) / "raw", Path(temp) / "marked.jpg"
                    source_copy.write_bytes(raw)
                    marked_image(image, row["detections"]).save(overlay, quality=94)
                    source_copy.replace(raw_path)
                    overlay.replace(marked_path)
                row["photo_files"] = {"raw": str(raw_path), "marked": str(marked_path)}
            except (RuntimeError, ValueError, OSError) as exc:
                row.update(status="inference_error", error=str(exc))
        records.append(row)
    elapsed = time.perf_counter() - start
    text = io.StringIO(newline="")
    portion_fields = (
        ["fraction", "fraction_source"] if detector.config.get("portions") else []
    )
    writer = csv.DictWriter(text, fieldnames=FIELDS + portion_fields)
    writer.writeheader()
    for record in records:
        base = {key: record[key] for key in ("photo_id", "status", "error")}
        if not record["detections"]:
            writer.writerow(base)
        else:
            for d in record["detections"]:
                coords = dict(zip(("x1", "y1", "x2", "y2"), d["bbox"]))
                writer.writerow(
                    dict(
                        base,
                        class_id=d["class_id"],
                        label=d["label"],
                        confidence=d["confidence"],
                        **{column: d.get(column, "") for column in portion_fields},
                        **coords,
                    )
                )
    atomic_text(out, text.getvalue())
    failed = sum(record["status"] != "ok" for record in records)
    write(
        out.with_suffix(".json"),
        {
            "created_at": datetime.now(UTC).isoformat(),
            "config": detector.config,
            "config_sha256": sha(config),
            "csv_sha256": sha(out),
            "elapsed_seconds": elapsed,
            "hardware": hardware(),
            "photos": len(records),
            "errors": failed,
            "records": records,
        },
    )
    print(f"{out}: фото {len(files)}, ошибок {failed}, время {elapsed:.2f} с")
    return failed
