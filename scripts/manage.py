"""Dataset, training, evaluation and frozen batch commands. Run from the project root."""

import argparse
import csv
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from app.core import ROOT, Detector, load_config
from scripts.batch import batch, write
from scripts.dataset import inspect_manifest, prepare


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="cmd", required=True)
    for name in ("check-data", "prepare"):
        p = sub.add_parser(name)
        p.add_argument("manifest")
        if name == "prepare":
            p.add_argument("--output", default="data/prepared")
    p = sub.add_parser("train")
    p.add_argument("--manifest", default="data/own/manifest.json")
    p.add_argument("--data", default="data/prepared/data.yaml")
    p.add_argument("--epochs", type=int, default=50)
    p = sub.add_parser("evaluate")
    p.add_argument("manifest")
    p.add_argument("--config", default="configs/model.json")
    p.add_argument("--output", default="reports/own-metrics.json")
    p.add_argument("--select-threshold", action="store_true")
    p.add_argument("--selected-config", default="configs/selected.json")
    p = sub.add_parser("freeze")
    p.add_argument("--config", default="configs/model.json")
    p.add_argument("--output", default="configs/frozen.json")
    p = sub.add_parser("batch")
    p.add_argument("folder")
    p.add_argument("--output", default="exports/answers.csv")
    p.add_argument("--config", default="configs/portions-frozen.json")
    p.add_argument("--expect", type=int)
    p = sub.add_parser("convert")
    p.add_argument("csv")
    p.add_argument("--output", default="exports/form-fields.json")
    return cli


def train(args, yaml_path, report):
    from ultralytics import YOLO

    initial = load_config("configs/model.json")
    model = YOLO(str(ROOT / initial["weights"]))
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=640,
        batch=2,
        workers=0,
        device="cpu",
        seed=42,
        deterministic=True,
        amp=False,
        project=str(ROOT / "runs"),
        name="own",
        exist_ok=False,
    )
    directory = Path(model.trainer.save_dir)
    best = directory / "weights/best.pt"
    config_path = directory / "candidate.json"
    write(
        config_path,
        {
            "weights": str(best.relative_to(ROOT)),
            "confidence": 0.25,
            "nms_iou": 0.5,
            "imgsz": 640,
            "device": "cpu",
            "status": "own candidate",
        },
    )
    write(
        directory / "provenance.json",
        {
            "initial": initial,
            "dataset": report,
            "candidate": load_config(config_path),
            "command": sys.argv,
        },
    )
    write("configs/candidate.json", load_config(config_path))
    print(directory, config_path)


def main(argv=None):
    a = parser().parse_args(argv)
    if a.cmd in {"check-data", "prepare", "train", "evaluate"}:
        report, rows = inspect_manifest(a.manifest)
        write("reports/data-check.json", report)
        if a.cmd == "check-data" or not report["passed"]:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["passed"]:
            return 2
        if a.cmd == "prepare":
            print(prepare(rows, report, a.output))
        if a.cmd == "train":
            if Path(a.data).name != "data.yaml" or a.epochs < 1:
                raise ValueError(
                    "Укажите --data каталог/data.yaml и положительное число эпох"
                )
            train(a, prepare(rows, report, Path(a.data).parent), report)
        if a.cmd == "evaluate":
            from scripts.metrics import evaluate

            metrics = evaluate(
                a.manifest, Detector(load_config(a.config)), a.select_threshold
            )
            metrics["dataset_sha256"] = report["dataset_sha256"]
            write(a.output, metrics)
            if a.select_threshold:
                write(a.selected_config, metrics["config"])
            print(a.output)
    elif a.cmd == "freeze":
        config = load_config(a.config)
        config.update(frozen_at=datetime.now(UTC).isoformat())
        write(a.output, config)
        print(a.output)
    elif a.cmd == "batch":
        return 2 if batch(a.folder, a.output, a.config, a.expect) else 0
    elif a.cmd == "convert":
        with open(a.csv, encoding="utf-8", newline="") as stream:
            write(a.output, list(csv.DictReader(stream)))
        print(a.output)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, TypeError) as exc:
        sys.exit(f"Ошибка: {exc}")
