import json

import pytest
from PIL import Image

from app.core import load_config
from scripts.dataset import inspect_manifest, prepare
from scripts.metrics import average_precision, summarize


def test_quota_including_total_and_preparation_retry(tmp_path):
    entries = []
    for i in range(200):
        split = "train" if i < 150 else "val"
        empty = i < 30 or 150 <= i < 160
        Image.new("RGB", (4, 3), (i, 1, 2)).save(tmp_path / f"{i}.png")
        labels = "" if empty else "\n".join(f"{cid} 0.5 0.5 1 1" for cid in range(4))
        (tmp_path / f"{i}.txt").write_text(labels)
        entries.append(
            {
                "image": f"{i}.png",
                "label": f"{i}.txt",
                "group": f"scene-{i}",
                "split": split,
                "source": "own",
                "eligible": True,
            }
        )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(entries))
    report, rows = inspect_manifest(manifest)
    assert report["passed"] and report["total"]["positive"] == 160
    assert min(report["total"]["objects"].values()) == 160
    dest = tmp_path / "prepared"
    assert prepare(rows, report, dest) == prepare(rows, report, dest)
    assert len(list((dest / "images/val").glob("*.png"))) == 50
    next((dest / "labels/train").glob("*.txt")).write_text("changed")
    with pytest.raises(ValueError, match="изменилась"):
        prepare(rows, report, dest)
    for i in [*range(70, 150), *range(175, 200)]:
        path = tmp_path / f"{i}.txt"
        path.write_text("\n".join(path.read_text().splitlines()[:3]))
    report, _ = inspect_manifest(manifest)
    assert report["splits"]["train"]["objects"]["orange"] == 40
    assert report["splits"]["val"]["objects"]["orange"] == 15
    assert not report["passed"]
    assert report["total"]["objects"]["orange"] == 55


def test_weights_checksum(tmp_path):
    weights = tmp_path / "candidate.pt"
    weights.write_bytes(b"other")
    config = tmp_path / "frozen.json"
    config.write_text(json.dumps({"weights": str(weights), "sha256": "wrong"}))
    with pytest.raises(ValueError, match="Хеш весов"):
        load_config(config)


def test_wrong_class_and_empty_frame():
    box = [0, 0, 10, 10]
    pred = {"class_id": 2, "bbox": box, "confidence": 0.9}
    frames = [
        {"truth": [{"class_id": 1, "bbox": box}], "predictions": [pred]},
        {"truth": [], "predictions": [pred]},
    ]
    metrics = summarize(frames, 0.25)
    assert metrics["mae_total_photo"] == 0.5 and metrics["mae_photo_class"] == 3 / 8
    assert metrics["classes"]["banana"]["fp"] == 2
    assert metrics["macro_f1"] == metrics["mAP50_95"] == 0
    assert average_precision([(0.9, 0), (0.9, 1)], 1) == 0.5
