"""Single-process local API. Only explicitly saved scenes enter SQLite."""

import json
import threading
from collections import OrderedDict

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from app.core import ROOT, Detector, Store, analyze

app = FastAPI(title="Поиск 4 фруктов")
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


@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "app/index.html").read_text(encoding="utf-8")


@app.get("/demo.jpg", include_in_schema=False)
def demo_photo():
    return FileResponse(ROOT / "data/examples/table.jpg", media_type="image/jpeg")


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
    with draft_lock:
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
def save(id: str):
    with draft_lock:
        if id not in drafts:
            return lookup(id)[0]
        scene, image = drafts[id]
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
