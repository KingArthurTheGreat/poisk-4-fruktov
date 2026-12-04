"""Actual HTTP acceptance; run before AND after restarting uvicorn."""

import argparse
import hashlib
import json
from pathlib import Path

import httpx

p = argparse.ArgumentParser()
p.add_argument("--verify-restart", action="store_true")
a = p.parse_args()
client = httpx.Client(base_url="http://127.0.0.1:8000", timeout=120)
report = Path("reports/acceptance.json")
if not a.verify_restart:
    records = []
    for name in ["apple.jpg", "banana.png", "no-fruit.jpg"]:
        path = Path("data/demo") / name
        r = client.post("/api/analyze", files={"file": (name, path.read_bytes())})
        r.raise_for_status()
        scene = r.json()
        assert sum(scene["counts"].values()) == sum(
            d.get("fraction", 1) for d in scene["detections"]
        )
        assert len(scene["counts"]) == 4
        saved = client.post("/api/scenes/" + scene["id"] + "/save")
        saved.raise_for_status()
        assert saved.json() == scene
        exported = client.get("/api/scenes/" + scene["id"] + "/export")
        assert exported.json() == scene
        records.append(
            {
                "scene": scene,
                "image_sha256": hashlib.sha256(
                    client.get(scene["image_url"]).content
                ).hexdigest(),
            }
        )
    r = client.post("/api/analyze", files={"file": ("broken.jpg", b"broken")})
    assert r.status_code == 422
    report.write_text(
        json.dumps({"records": records, "restart_verified": False}, indent=2)
    )
    print("JPEG, PNG, counters, save, exports, corrupt input: PASS")
else:
    data = json.loads(report.read_text())
    history = client.get("/api/scenes").json()
    exports = client.get("/api/export").json()
    for rec in data["records"]:
        s = rec["scene"]
        assert s in history and s in exports
        assert client.get("/api/scenes/" + s["id"]).json() == s
        assert (
            hashlib.sha256(client.get(s["image_url"]).content).hexdigest()
            == rec["image_sha256"]
        )
    data["restart_verified"] = True
    report.write_text(json.dumps(data, indent=2))
    Path("exports/history.json").write_text(
        json.dumps(exports, ensure_ascii=False, indent=2)
    )
    print("Restart, history, images, full JSON export: PASS")
