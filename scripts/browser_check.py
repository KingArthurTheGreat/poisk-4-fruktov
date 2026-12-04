"""Real browser + two successive server processes. Uses a temporary DB by default."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

from app.core import CLASSES, ROOT, counts
from scripts.batch import write


@contextmanager
def serve(port, database):
    url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryFile() as logs:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=ROOT,
            stdout=logs,
            stderr=logs,
            env=dict(
                os.environ,
                FRUIT_DB=str(database),
                FRUIT_PHOTOS=str(database.parent / "photos"),
            ),
        )
        try:
            for _ in range(150):
                if proc.poll() is not None:
                    logs.seek(0)
                    raise RuntimeError(logs.read().decode())
                try:
                    if httpx.get(url + "/api/scenes").is_success:
                        break
                except httpx.ConnectError:
                    pass
                time.sleep(0.1)
            else:
                raise RuntimeError("Сервер не запустился")
            yield url, proc.pid
        finally:
            proc.terminate()
            proc.wait(timeout=20)


def verify_display(page, scene):
    page.wait_for_function(
        "name => document.querySelector('#filename').textContent === name",
        arg=scene["filename"],
    )
    assert page.locator("#canvas").is_visible()
    assert page.locator("#canvas").evaluate("(e) => [e.width,e.height]") == [
        scene["width"],
        scene["height"],
    ]
    assert float(page.locator("#total").inner_text().replace(",", ".")) == sum(
        scene["counts"].values()
    )
    assert [
        float(v.replace(",", ".")) for v in page.locator("#stats b").all_text_contents()
    ] == [scene["counts"][key] for key in CLASSES.values()]
    assert scene["counts"] == counts(scene["detections"])
    labels = {
        "apple": "Яблоко",
        "banana": "Банан",
        "pear": "Груша",
        "orange": "Апельсин",
    }
    rows = page.locator("#details tbody tr")
    assert rows.count() == len(scene["detections"])
    for row, det in zip(rows.all(), scene["detections"]):
        cells = row.locator("td").all_text_contents()
        assert cells[0] == labels[det["label"]]
        assert (
            abs(float(cells[1].removesuffix("%")) - det["confidence"] * 100) <= 0.050001
        )
        assert list(map(float, cells[2].split(", "))) == det["bbox"]
        x1, y1, x2, y2 = det["bbox"]
        assert 0 <= x1 < x2 <= scene["width"] and 0 <= y1 < y2 <= scene["height"]


def upload(page, file):
    with page.expect_response(
        lambda r: r.url.endswith("/api/analyze"), timeout=120000
    ) as event:
        page.locator("#file").set_input_files(str(file))
    assert event.value.ok, event.value.text()
    scene = event.value.json()
    verify_display(page, scene)
    return scene


def export(page, selector, target):
    with page.expect_download() as downloading:
        page.locator(selector).click()
    downloading.value.save_as(target)
    return json.loads(target.read_text())


def run(out, database, channel):
    out.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=channel)
        page = browser.new_page(
            viewport={"width": 1360, "height": 920}, device_scale_factor=1
        )
        page_errors = []
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        saved = []
        with serve(port, database) as (url, first_pid):
            page.goto(url)
            page.select_option("#sample", "images-2.jpeg")
            with page.expect_response(
                lambda r: r.url.endswith("/api/analyze"), timeout=120000
            ) as event:
                page.locator("#demo").click()
            assert event.value.ok
            example = event.value.json()
            assert example["filename"] == "images-2.jpeg"
            verify_display(page, example)
            for relative in [
                "examples/edge.png",
                "examples/orange.png",
                "demo/pear.jpg",
                "examples/pear.png",
                "examples/table.jpg",
                "examples/cup.png",
            ]:
                scene = upload(page, ROOT / "data" / relative)
                if scene["filename"] == "edge.png":
                    assert (
                        scene["counts"]["banana"]
                        and scene["detections"][0]["bbox"][2] > 0.98 * scene["width"]
                    )
                if scene["filename"] == "orange.png":
                    assert scene["counts"]["orange"]
                if scene["filename"] == "pear.jpg":
                    assert scene["counts"]["pear"]
                if scene["filename"] not in ("table.jpg", "cup.png"):
                    continue
                if scene["filename"] == "table.jpg":
                    assert scene["counts"] == {
                        "apple": 2,
                        "banana": 1,
                        "pear": 0,
                        "orange": 0,
                    }
                    canvas = page.locator("#canvas")
                    overlay = canvas.evaluate("(e) => e.toDataURL()")
                    page.locator("#boxes").uncheck()
                    assert canvas.evaluate("(e) => e.toDataURL()") != overlay
                    page.locator("#boxes").check()
                    assert canvas.evaluate("(e) => e.toDataURL()") == overlay
                    page.screenshot(path=out / "desktop.png")
                    page.set_viewport_size({"width": 390, "height": 844})
                    verify_display(page, scene)
                    assert page.evaluate(
                        "document.documentElement.scrollWidth <= innerWidth"
                    )
                    page.screenshot(path=out / "mobile.png", full_page=True)
                    page.set_viewport_size({"width": 1360, "height": 920})
                else:
                    assert scene["counts"] == dict.fromkeys(CLASSES.values(), 0)
                with page.expect_response(lambda r: r.url.endswith("/save")) as event:
                    page.locator("#save").click()
                assert event.value.json() == scene
                saved.append(scene)
            page.wait_for_selector("#file:enabled", state="attached")
            page.locator("#file").set_input_files(str(ROOT / "data/demo/broken.jpg"))
            page.wait_for_selector("#status[data-error]")
        with serve(port, database) as (url, second_pid):
            page.goto(url)
            for scene in saved:
                page.locator("#history button").filter(
                    has_text=scene["filename"]
                ).first.click()
                verify_display(page, scene)
                raw = page.request.get(url + scene["image_url"]).body()
                assert hashlib.sha256(raw).hexdigest() == scene["image_sha256"]
                target = out / (Path(scene["filename"]).stem + ".json")
                assert export(page, "#export", target) == scene
            history = export(page, "a[href='/api/export']", out / "history.json")
            assert all(s in history for s in saved)
            assert history == page.request.get(url + "/api/scenes").json()
        browser.close()
        assert not page_errors, page_errors
        assert first_pid != second_pid
        write(
            out / "result.json",
            {
                "restart_verified": True,
                "server_pids": [first_pid, second_pid],
                "database": str(database),
                "saved_scene_ids": [s["id"] for s in saved],
                "history_count": len(history),
                "page_errors": page_errors,
            },
        )
        print(
            f"PASS: JPEG/PNG, boxes/counts, zero, damaged input, save, restart, image and JSON. {out}"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("reports/check-latest"))
    cli.add_argument(
        "--database", type=Path, help="Сохранить две тестовые сцены в этой БД"
    )
    cli.add_argument("--channel", default="chrome")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        run(args.out, args.database or Path(tmp) / "scenes.sqlite3", args.channel)
