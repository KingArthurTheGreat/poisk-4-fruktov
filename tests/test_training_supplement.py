import json

from app.core import ROOT, sha
from scripts.dataset import read_labels


def test_supplement_contains_the_three_originals_and_diverse_training_data():
    base = ROOT / "data/training-supplement"
    rows = json.loads((base / "manifest.json").read_text())
    user_files = {r["filename"] for r in rows if r["origin"] == "user-provided"}
    original_hashes = {
        "images.jpeg": "573c386fba3cc55ed83b2ff40cb381a3e414e4a86b1571ce717af36d9e794592",
        "images-2.jpeg": "956731062c862fde5e514b9a0f5e972c1c2bcf86b6d1ba4df473d26778c959df",
        "images-3.jpeg": "74f5785037f1fc6ec5f4466f3e6c2f7e5375561a31b4c01bc67c31d938f87706",
    }
    assert user_files == set(original_hashes)
    assert len({r["sha256"] for r in rows}) == len(rows)
    classes = set()
    for row in rows:
        assert row["split"] == "train" and not row["eligible"]
        assert sha(base / row["image"]) == row["sha256"]
        boxes = read_labels(base / row["label"])
        assert len(row["fractions"]) == len(boxes)
        classes.update(box[0] for box in boxes)
        if row["filename"] in user_files:
            assert row["sha256"] == original_hashes[row["filename"]]
            assert len(boxes) > 1
            assert all(box[0] == 1 for box in boxes)
    assert {1, 2, 3} <= classes
