"""Write paired original and marked photographs for local attachment."""

import colorsys
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLORS = {
    "apple": "#a03334",
    "banana": "#725d0d",
    "pear": "#416c40",
    "lemon": "#897008",
    "mandarin": "#c05219",
    "persimmon": "#914125",
    "orange": "#a74815",
}
from app.classes import PRODUCE_CLASSES

for cid, name in PRODUCE_CLASSES.items():
    if name not in COLORS:
        rgb = colorsys.hsv_to_rgb((cid * 0.382) % 1, 0.65, 0.65)
        COLORS[name] = "#" + "".join(f"{round(c * 255):02x}" for c in rgb)

ROOT = Path(__file__).resolve().parents[1]


def marked_image(image, detections):
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    scale = max(1, round(max(canvas.size) / 650))
    font = ImageFont.load_default(size=min(44, max(13, scale * 8)))
    compact = len(detections) >= 15
    if compact:
        font = ImageFont.load_default(size=max(10, min(30, scale * 6)))
    for index, detection in enumerate(detections, 1):
        left, top, right, bottom = detection["bbox"]
        color = COLORS[detection["label"]]
        draw.rectangle((left, top, right, bottom), outline=color, width=scale + 1)
        fraction = detection.get("fraction", 1)
        label = f"{index} {detection['label']} {fraction:g}"
        if compact:
            label = str(index) if fraction == 1 else f"{index}·{fraction:g}"
            left, top = (left + right) / 2, (top + bottom) / 2
        w = int(draw.textlength(label, font=font)) + 6
        h = font.size + 6
        x, y = max(0, min(left, canvas.width - w)), max(0, top - h)
        draw.rectangle((x, y, x + w, y + h), fill=color)
        draw.text((x + 3, y + 1), label, font=font, fill="white")
    if compact:
        x = 3
        for name in dict.fromkeys(d["label"] for d in detections):
            w = round(draw.textlength(name, font=font)) + 8
            draw.rectangle((x, 3, x + w, 8 + font.size), fill=COLORS[name])
            draw.text((x + 4, 4), name, font=font, fill="white")
            x += w + 2
    return canvas


# При ручной правке raw приходит как None: исходник уже записан, обновить нужно разметку.
def archive_scene(scene, raw, oriented):
    base = Path(os.environ.get("FRUIT_PHOTOS", ROOT / "photo-examples/scenes"))
    dest = base / scene["id"]
    dest.mkdir(parents=True, exist_ok=True)
    if raw is None:
        (original,) = dest.glob("raw.*")
        ext = original.suffix[1:]
    else:
        ext = "jpg" if raw.startswith(b"\xff\xd8") else "png"
    # Publish each complete revision atomically; scene.json identifies its marked image.
    fingerprint = hashlib.sha256(
        json.dumps(scene["detections"], sort_keys=True).encode()
    ).hexdigest()[:16]
    marked = f"marked-{fingerprint}.jpg"
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        if not (dest / f"raw.{ext}").exists():
            (stage / f"raw.{ext}").write_bytes(raw)
            (stage / f"raw.{ext}").replace(dest / f"raw.{ext}")
        with Image.open(io.BytesIO(oriented)) as image:
            marked_image(image, scene["detections"]).save(stage / marked, quality=94)
        (stage / marked).replace(dest / marked)
        payload = dict(scene, raw_file=f"raw.{ext}", marked_file=marked)
        (stage / "scene.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2)
        )
        (stage / "scene.json").replace(dest / "scene.json")
    return dest / marked
