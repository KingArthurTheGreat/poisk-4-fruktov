"""Single-process local API. Only explicitly saved scenes enter SQLite."""

import json
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from app.classes import PRODUCE_CLASSES, RUSSIAN
from app.core import ROOT, Detector, Store, analyze, counts, scene_classes, update_mass
from app.photo_files import archive_scene


class Mark(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    index: int | None = Field(default=None, ge=0)
    class_id: int = Field(ge=1, le=len(PRODUCE_CLASSES))
    fraction: Literal[0.1, 0.25, 0.5, 0.75, 1]
    bbox: tuple[float, float, float, float]


app = FastAPI(title="Поиск фруктов")
app.mount("/static", StaticFiles(directory=ROOT / "app/static"), name="static")
store = Store()
drafts = OrderedDict()
draft_lock = threading.Lock()
model_lock = threading.Lock()
model = None


def detector():
    global model
    with model_lock:
        if model is None:
            model = Detector()
        return model


@app.get("/api/class-catalog.js", include_in_schema=False)
def class_catalog():
    catalog = {name: {"id": cid, "singular": RUSSIAN[cid - 1]}
               for cid, name in PRODUCE_CLASSES.items()}
    return Response("const classCatalog = " + json.dumps(catalog, ensure_ascii=False) + ";",
                    media_type="application/javascript")


@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "app/index.html").read_text(encoding="utf-8")


@app.get("/demo.jpg", include_in_schema=False)
def demo_photo():
    return FileResponse(ROOT / "data/examples/table.jpg", media_type="image/jpeg")


SAMPLES = {
    "table.jpg": "data/examples/table.jpg",
    "pear.jpg": "data/demo/pear.jpg",
    "orange.jpg": "data/demo/orange.jpg",
    "lemon.jpg": "data/demo/lemon.jpg",
    "mandarin.jpg": "data/demo/mandarin.jpg",
    "persimmon.jpg": "data/demo/persimmon.jpg",
    "mixed.jpg": "data/demo/mixed.jpg",
    'images.jpeg': 'data/training-supplement/images/images.jpeg',
    'images-2.jpeg': 'data/training-supplement/images/images-2.jpeg',
    'images-3.jpeg': 'data/training-supplement/images/images-3.jpeg',

}


@app.get("/samples/{name}", include_in_schema=False)
def sample_photo(name: str):
    if name not in SAMPLES:
        raise HTTPException(404, "Пример не найден")
    return FileResponse(ROOT / SAMPLES[name], media_type="image/jpeg")


@app.post("/api/analyze")
def process(file: UploadFile):
    raw = file.file.read(20 * 1024**2 + 1)
    if len(raw) > 20 * 1024**2:
        raise HTTPException(413, "Максимум 20 МБ")
    runtime = detector()
    try:
        scene, image = analyze(raw, file.filename or "photo", runtime)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    archive_scene(scene, raw, image)
    with draft_lock:
        # Держим сцену в памяти до решения пользователя. Сначала вытесняем самые старые черновики.
        drafts[scene["id"]] = (scene, image)
        while (
            len(drafts) > 32
            or sum(len(data) for _, data in drafts.values()) > 128 * 1024**2
        ):
            drafts.popitem(last=False)
    return scene


def lookup(scene_id):
    try:
        return store.get(scene_id)
    except KeyError as exc:
        raise HTTPException(
            404, "Сцена недоступна. Откройте фотографию ещё раз."
        ) from exc


@app.post("/api/scenes/{id}/save")
def save(id: str, marks: list[Mark] | None = None):
    with draft_lock:
        # При повторном нажатии «Сохранить» тот же UUID уже может находиться в истории.
        if id not in drafts:
            return lookup(id)[0]
        scene, image = drafts[id]
        if marks is not None:
            if len(marks) > 600:
                raise HTTPException(422, "Максимум 600 рамок")
            items, seen = [], set()
            supported = scene_classes(scene["config"])
            for mark in marks:
                if mark.class_id not in supported:
                    raise HTTPException(422, "Этот класс отсутствует в конфигурации сцены")
                l, t, r, b = mark.bbox
                if not (0 <= l < r <= scene["width"] and 0 <= t < b <= scene["height"]):
                    raise HTTPException(422, "Рамка выходит за границы кадра")
                # У нарисованной вручную рамки нет исходного индекса и оценки уверенности YOLO.
                if mark.index is None:
                    items.append(
                        {
                            "class_id": mark.class_id,
                            "label": supported[mark.class_id],
                            "confidence": None,
                            "bbox": list(mark.bbox),
                            "fraction": mark.fraction,
                            "fraction_source": "manual",
                            "source": "manual",
                        }
                    )
                    continue
                if mark.index >= len(scene["detections"]) or mark.index in seen:
                    raise HTTPException(422, "Недопустимый номер исходной рамки")
                seen.add(mark.index)
                old = scene["detections"][mark.index]
                if old["class_id"] != mark.class_id or list(mark.bbox) != old["bbox"]:
                    raise HTTPException(
                        422, "Для новой рамки используйте ручное добавление"
                    )
                item = dict(old)
                if old.get("fraction", 1) != mark.fraction:
                    item.update(
                        fraction=mark.fraction,
                        fraction_source="manual",
                        review_fraction=False,
                    )
                items.append(item)
            scene = dict(scene, detections=items, counts=counts(items, supported))
            update_mass(scene)
            archive_scene(scene, None, image)
        store.save(scene, image)
        del drafts[id]
        return scene


@app.get("/api/scenes")
def history():
    return store.all()


def attachment(data, name):
    return Response(
        json.dumps(data, ensure_ascii=False, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


@app.get("/api/export")
def export_all():
    return attachment(store.all(), "history.json")


@app.get("/api/scenes/{id}")
def get(id: str):
    return lookup(id)[0]


@app.get("/api/scenes/{id}/export")
def export(id: str):
    return attachment(get(id), f"scene-{id}.json")


@app.get("/api/scenes/{id}/image")
def image(id: str):
    with draft_lock:
        pair = drafts.get(id)
    return Response((pair or lookup(id))[1], media_type="image/png")


@app.get("/api/scenes/{id}/photo/{kind}")
def photo_attachment(id: str, kind: Literal["raw", "marked"]):
    scene, oriented = lookup(id)
    directory = (
        Path(os.environ.get("FRUIT_PHOTOS", ROOT / "photo-examples/scenes")) / id
    )
    if not (directory / "scene.json").is_file():
        archive_scene(scene, oriented, oriented)
    paths = json.loads((directory / "scene.json").read_text())
    target = directory / paths[kind + "_file"]
    return FileResponse(target, filename=f"{id}-{kind}{target.suffix}")
