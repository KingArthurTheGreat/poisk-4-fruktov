import io
import json

import pytest
from PIL import Image

from app.core import Store, counts, decode
from scripts.dataset import validate
from scripts.metrics import iou, match


def test_store_restart(tmp_path):
    p = tmp_path / "db"
    s = Store(p)
    scene = {
        "id": "one",
        "detections": [],
        "counts": counts([]),
        "created_at": "2026-12-04T00:00:00Z",
    }
    s.save(scene, b"photo")
    s.save(scene, b"other")
    reopened = Store(p)
    assert reopened.all() == [scene]
    assert reopened.get("one") == (scene, b"photo")


def test_counts():
    assert counts([{"class_id": 1}, {"class_id": 1}, {"class_id": 3}]) == {
        "apple": 2,
        "banana": 0,
        "pear": 1,
        "orange": 0,
    }


def test_decode():
    for fmt in ["JPEG", "PNG"]:
        f = io.BytesIO()
        Image.new("RGB", (32, 20)).save(f, format=fmt)
        assert decode(f.getvalue()).size == (32, 20)
    with pytest.raises(ValueError, match="Не удалось прочитать"):
        decode(b"broken")


def test_matching_one_to_one():
    t = [{"class_id": 1, "bbox": [0, 0, 10, 10]}]
    p = [
        {"class_id": 1, "bbox": [0, 0, 10, 10], "confidence": 0.9},
        {"class_id": 1, "bbox": [0, 0, 10, 10], "confidence": 0.8},
    ]
    assert match(p, t, 1, 0.5) == [(0.9, 1), (0.8, 0)]
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1


def test_quota_and_leakage(tmp_path):
    for i in [0, 1]:
        Image.new("RGB", (10 + i, 10)).save(tmp_path / f"{i}.png")
        (tmp_path / f"{i}.txt").write_text("")
    rows = [
        {
            "image": f"{i}.png",
            "label": f"{i}.txt",
            "source": "own",
            "eligible": True,
            "split": s,
            "group": "same",
        }
        for i, s in enumerate(["train", "val"])
    ]
    (tmp_path / "m.json").write_text(json.dumps(rows))
    r = validate(tmp_path / "m.json")
    assert not r["passed"]
    assert "Утечка группы same" in r["errors"]
    assert r["total"]["negative"] == 2


def test_metrics_exact(tmp_path):
    from scripts.metrics import evaluate

    Image.new("RGB", (100, 100)).save(tmp_path / "a.png")
    (tmp_path / "a.txt").write_text("0 0.5 0.5 0.4 0.4\n")
    (tmp_path / "m.json").write_text(
        json.dumps(
            [
                {
                    "image": "a.png",
                    "label": "a.txt",
                    "split": "val",
                    "source": "own",
                    "eligible": True,
                    "group": "fixture",
                }
            ]
        )
    )

    class D:
        def __init__(self):
            self.config = {"confidence": 0.25}

        def predict(self, im, threshold=None):
            return [{"class_id": 1, "bbox": [30, 30, 70, 70], "confidence": 0.9}]

    r = evaluate(tmp_path / "m.json", D())
    assert r["classes"]["apple"]["f1"] == 1
    assert r["classes"]["apple"]["ap50"] == 1
    assert r["macro_f1"] == 0.25
    assert r["mAP50"] == 0.25
    assert r["mae_photo_class"] == 0


def test_batch_keeps_empty_and_errors(tmp_path, monkeypatch):
    import scripts.batch as module

    monkeypatch.setenv("FRUIT_BATCH_PHOTOS", str(tmp_path / "pairs"))
    source = tmp_path / "input"
    source.mkdir()
    Image.new("RGB", (16, 16)).save(source / "empty.png")
    (source / "bad.jpg").write_bytes(b"bad")
    config = tmp_path / "frozen.json"
    config.write_text('{"sha256":"test","frozen_at":"2026-12-04"}')

    class D:
        def __init__(self, c):
            self.config = c

        def predict(self, image):
            return []

    monkeypatch.setattr(module, "Detector", D)
    monkeypatch.setattr(module, "load_config", lambda p: {"confidence": 0.25})
    monkeypatch.setattr(module, "hardware", lambda: {"cpu": "test"})
    output = tmp_path / "output.csv"
    assert module.batch(source, output, config) == 1
    r = json.loads(output.with_suffix(".json").read_text())
    assert r["photos"] == 2
    assert r["records"][0]["status"] == "read_error"
    assert r["records"][1]["counts"] == {
        "apple": 0,
        "banana": 0,
        "pear": 0,
        "orange": 0,
    }
    import csv

    rows = list(csv.DictReader(output.open()))
    assert len(rows) == 2
    assert rows[1]["class_id"] == ""
