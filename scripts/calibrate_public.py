"""Choose size, confidence and NMS IoU for the four-class detector on public validation."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from app.core import CLASSES, Detector, load_config
from scripts.batch import write
from scripts.metrics import match
from scripts.score_portions import validation_samples


def calibrate(path, gallery):
    config = load_config(path)
    config.pop("portions", None)
    config.pop("tiled_classes", None)
    config.pop("recovery", None)
    detector = Detector(config.copy())
    samples = list(validation_samples(gallery))
    if not samples:
        raise ValueError("Отсутствуют исходные валидационные фотографии")
    support = Counter(obj["class_id"] for _, _, truth in samples for obj in truth)
    grid = []
    sizes = sorted({config["imgsz"], 640})
    for size, nms in product(sizes, [0.50, 0.65]):
        detector.config.update(imgsz=size, nms_iou=nms)
        matches = {cid: [] for cid in CLASSES}
        for _, image, truth in samples:
            predictions = detector.predict(image, threshold=0.015)
            for cid in CLASSES:
                matches[cid].extend(match(predictions, truth, cid, 0.5))
        for confidence in [0.20, 0.25, 0.30, 0.35, 0.40]:
            f1 = []
            for cid, pairs in matches.items():
                flags = [ok for score, ok in pairs if score >= confidence]
                f1.append(2 * sum(flags) / max(1, support[cid] + len(flags)))
            grid.append(
                {
                    "imgsz": size,
                    "nms_iou": nms,
                    "confidence": confidence,
                    "macro_f1": sum(f1) / len(f1),
                }
            )
    best = max(
        grid,
        key=lambda row: (
            row["macro_f1"],
            -abs(row["imgsz"] - config["imgsz"]),
            -abs(row["nms_iou"] - 0.5),
            -abs(row["confidence"] - 0.25),
        ),
    )
    return {
        "photos": len(samples),
        "weights_sha256": config["sha256"],
        "selected": best,
        "grid": grid,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/app.json"))
    parser.add_argument("--gallery", type=Path, default=Path("photo-examples/training"))
    parser.add_argument(
        "--output", type=Path, default=Path("reports/public-threshold.json")
    )
    args = parser.parse_args()
    write(args.output, calibrate(args.config, args.gallery))
    print(args.output)
