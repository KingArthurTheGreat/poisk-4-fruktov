import io
import json

from fastapi.testclient import TestClient
from PIL import Image

from app import main
from app.core import Store, counts


def test_overlapping_fruit_and_quarters_survive_export(tmp_path, monkeypatch):
    folder = tmp_path / "photos"
    monkeypatch.setenv("FRUIT_PHOTOS", str(folder))
    monkeypatch.setattr(main, "store", Store(tmp_path / "scenes.db"))

    class Model:
        def __init__(self):
            self.config = {}

        def predict(self, image):
            return [
                {
                    "class_id": 2,
                    "label": "banana",
                    "bbox": [2, 4, 50, 37],
                    "confidence": 0.88,
                    "fraction": 1,
                },
                {
                    "class_id": 2,
                    "label": "banana",
                    "bbox": [5, 8, 56, 39],
                    "confidence": 0.81,
                    "fraction": 1,
                },
            ]

    monkeypatch.setattr(main, "detector", lambda: Model())
    raw = io.BytesIO()
    Image.new("RGB", (80, 60), "white").save(raw, "JPEG")
    with TestClient(main.app) as client:
        scene = client.post(
            "/api/analyze", files={"file": ("a.jpg", raw.getvalue())}
        ).json()
        assert scene["counts"]["banana"] == 2
        url = "/api/scenes/" + scene["id"]
        marks = [
            {"index": i, "class_id": d["class_id"], "bbox": d["bbox"], "fraction": 1}
            for i, d in enumerate(scene["detections"])
        ]
        for cid, part, x in [(4, 0.5, 20), (4, 0.25, 28), (1, 0.75, 36)]:
            marks.append(
                {"index": None, "class_id": cid, "bbox": [x, 30, x + 9, 40], "fraction": part}
            )
        assert (
            client.post(url + "/save", json=[dict(marks[0], fraction=0.3)]).status_code
            == 422
        )
        assert (
            client.post(
                url + "/save", json=[dict(marks[-1], bbox=[10, 20, 5, 30])]
            ).status_code
            == 422
        )
        result = client.post(url + "/save", json=marks).json()
        assert result["counts"] == {"apple": 0.75, "banana": 2, "pear": 0, "orange": 0.75}
        assert client.get(url + "/export").json() == result
        assert client.get(url + "/photo/raw").content == raw.getvalue()
        assert Image.open(
            io.BytesIO(client.get(url + "/photo/marked").content)
        ).size == (80, 60)
        info = json.loads((folder / scene["id"] / "scene.json").read_text())
        assert info["detections"] == result["detections"]
        assert Store(tmp_path / "scenes.db").get(scene["id"])[0] == result


def test_no_fraction_in_old_scene_means_whole():
    assert counts([{"class_id": 1}, {"class_id": 1, "fraction": 0.25}])["apple"] == 1.25
