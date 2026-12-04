"""Prepare inputs, start private Kaggle training and install its verified weights."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from app.core import CLASSES, ROOT, Detector, load_config, sha
from scripts.batch import write

NOTEBOOK = ROOT / "kaggle/poisk-4-fruktov-yolo11.ipynb"


RUNTIME = "fruit4-yolo11-runtime"


def create_runtime():
    from kaggle import api

    api.authenticate()
    owner = api.get_config_value("username")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        initial = load_config(ROOT / "configs/model.json")
        shutil.copyfile(ROOT / initial["weights"], folder / "fruit4-initial.pt")
        packages = [
            "ultralytics==8.4.226",
            "ultralytics-platform==0.1.132",
            "ultralytics-thop==2.2.5",
            "nvidia-ml-py==13.615.71",
        ]
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "download",
                "--only-binary=:all:",
                "--no-deps",
                "-d",
                str(folder),
                *packages,
            ],
            check=True,
        )
        shutil.copyfile(ROOT / "models/SOURCE.md", folder / "MODEL-SOURCE.md")
        write(
            folder / "fruit4-runtime.json",
            {
                "initial_sha256": initial["sha256"],
                "wheels": {p.name: sha(p) for p in sorted(folder.glob("*.whl"))},
            },
        )
        write(
            folder / "dataset-metadata.json",
            {
                "id": f"{owner}/{RUNTIME}",
                "title": "Fruit4 YOLO11 runtime",
                "licenses": [{"name": "other"}],
                "description": "Pinned public Piyu12 YOLO11m weights (AGPL-3.0) and PyPI wheels for offline fruit detection training. Package-specific licenses and attribution are included in each wheel.",
            },
        )
        response = api.dataset_create_new(
            str(folder), public=False, convert_to_csv=False
        )
        if response.error:
            raise RuntimeError(response.error)
        print(response.url)


SUPPLEMENT = "fruit4-training-supplement"


def create_supplement():
    from kaggle import api

    api.authenticate()
    owner = api.get_config_value("username")
    base = ROOT / "data/training-supplement"
    rows = json.loads((base / "manifest.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with zipfile.ZipFile(
            folder / "fruit4-supplement.bundle", "w", zipfile.ZIP_DEFLATED
        ) as z:
            z.write(base / "manifest.json", "supplement-manifest.json")
            z.write(base / "SOURCES.md", "SOURCES.md")
            for row in rows:
                if row["split"] != "train" or sha(base / row["image"]) != row["sha256"]:
                    raise ValueError(f"Изменился исходник или выборка {row['image']}")
                for key in ("image", "label"):
                    z.write(base / row[key], row[key])
        write(
            folder / "dataset-metadata.json",
            {
                "id": f"{owner}/{SUPPLEMENT}",
                "title": "Fruit4 training supplement",
                "licenses": [{"name": "other"}],
                "description": "Private training input with user-provided scenes, Fruits-360 and selected images from Afsana Nadia. Source-specific credits and licenses in SOURCES.md.",
            },
        )
        response = api.dataset_create_new(
            str(folder), public=False, convert_to_csv=False
        )
        if response.error:
            raise RuntimeError(response.error)
        print(response.url)


def start(supplement=False):
    from kaggle import api

    api.authenticate()
    owner = api.get_config_value("username")
    if not owner:
        raise ValueError("Для запуска выполните .venv/bin/kaggle auth login")
    base_slug = f"{owner}/{NOTEBOOK.stem}-robust"
    slug = f"{owner}/{NOTEBOOK.stem}-diverse" if supplement else base_slug
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        shutil.copyfile(NOTEBOOK, folder / NOTEBOOK.name)
        write(
            folder / "kernel-metadata.json",
            {
                "id": slug,
                "title": "Poisk 4 fruktov YOLO11 "
                + ("diverse" if supplement else "robust"),
                "code_file": NOTEBOOK.name,
                "language": "python",
                "kernel_type": "notebook",
                "is_private": True,
                "enable_gpu": True,
                "enable_internet": False,
                "dataset_sources": [
                    "mbkinaci/fruit-images-for-object-detection",
                    "projectlzp201910094/pear640",
                    f"{owner}/{RUNTIME}",
                    *([f"{owner}/{SUPPLEMENT}"] if supplement else []),
                ],
                "kernel_sources": [base_slug] if supplement else [],
                "machine_shape": "NvidiaTeslaT4",
                "docker_image": "gcr.io/kaggle-gpu-images/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf",
            },
        )
        result = api.kernels_push(str(folder))
    if result is None or result.error:
        raise RuntimeError(
            getattr(result, "error", None) or "Kaggle не подтвердил запуск"
        )
    if result.invalidDatasetSources:
        raise ValueError(
            f"Kaggle не подключил входные данные: {result.invalidDatasetSources}"
        )
    print(result.url)
    print(f".venv/bin/kaggle kernels status {slug}")


def install(archive):
    base = ROOT / "runs/kaggle"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        stage = Path(tmp) / "candidate"
        stage.mkdir()
        with zipfile.ZipFile(archive) as source:
            names = (
                "best.pt",
                "results.csv",
                "args.yaml",
                "training.json",
                "public-split.json",
            )
            if "camera-defects.json" in source.namelist():
                names += ("camera-defects.json",)
            for name in names:
                with source.open(name) as stream, (stage / name).open("wb") as target:
                    shutil.copyfileobj(stream, target)
        report = json.loads((stage / "training.json").read_text())
        digest = sha(stage / "best.pt")
        if (
            digest != report["sha256"]
            or sha(stage / "public-split.json") != report["split_sha256"]
        ):
            raise ValueError("Контрольная сумма весов или манифеста не совпала")
        if (
            "quality_sha256" in report
            and sha(stage / "camera-defects.json") != report["quality_sha256"]
        ):
            raise ValueError("Хеш вариантов с дефектами съёмки не совпал")
        if report["names"] != list(CLASSES.values()):
            raise ValueError("В отчёте указан другой набор классов")
        destination = base / digest
        config = dict(
            load_config(ROOT / "configs/model.json"),
            weights=str(stage / "best.pt"),
            sha256=digest,
            status="public training candidate",
            imgsz=report["imgsz"],
        )
        detector = Detector(config)
        if detector.model.names != dict(enumerate(CLASSES.values())):
            raise ValueError("Порядок классов в весах не совпал с отчётом")
        if destination.exists():
            if any(sha(p) != sha(destination / p.name) for p in stage.iterdir()):
                raise ValueError("Ранее сохранённые результаты отличаются от архива")
        else:
            stage.rename(destination)
        config["weights"] = str((destination / "best.pt").relative_to(ROOT))
        config["portions"] = json.loads((ROOT / "configs/app.json").read_text())[
            "portions"
        ]
        write(destination / "candidate.json", config)
    print(destination / "candidate.json")
    return destination / "candidate.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("runtime")
    commands.add_parser("supplement")
    commands.add_parser("start").add_argument("--supplement", action="store_true")
    commands.add_parser("install").add_argument("archive", type=Path)
    args = parser.parse_args()
    if args.command == "runtime":
        create_runtime()
    elif args.command == "supplement":
        create_supplement()
    elif args.command == "start":
        start(args.supplement)
    else:
        install(args.archive)


if __name__ == "__main__":
    main()
