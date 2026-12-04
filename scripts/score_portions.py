"""Measure per-fruit counts and physical portions on annotated validation photos."""

import argparse
import json
from collections import Counter
from pathlib import Path

from app.core import CLASSES, Detector, counts, decode, load_config
from scripts.batch import write
from scripts.metrics import matched_objects


def validation_samples(gallery):
    for row in json.loads((gallery / "index.json").read_text()):
        if row["split"] != "val" or row["defect"] != "original":
            continue
        image = decode((gallery / row["raw"]).read_bytes())
        truth = []
        for line, fraction in zip(row["labels"], row["fractions"], strict=True):
            cid, *values = line.split()
            x, y, w, h = map(float, values)
            truth.append(
                {
                    "class_id": int(cid) + 1,
                    "fraction": fraction,
                    "bbox": [
                        (x - w / 2) * image.width,
                        (y - h / 2) * image.height,
                        (x + w / 2) * image.width,
                        (y + h / 2) * image.height,
                    ],
                }
            )
        yield row, image, truth


def score(config, gallery):
    detector = Detector(load_config(config))
    totals = {label: Counter() for label in CLASSES.values()}
    cut_matches = []
    total_error = 0
    evaluated = 0
    for row, image, truth in validation_samples(gallery):
        predicted = detector.predict(image)
        expected_counts, predicted_counts = counts(truth), counts(predicted)
        total_error += abs(
            sum(predicted_counts.values()) - sum(expected_counts.values())
        )
        evaluated += 1
        for cid, label in CLASSES.items():
            metrics = totals[label]
            targets = [t for t in truth if t["class_id"] == cid]
            pairs = list(matched_objects(predicted, truth, cid, 0.5))
            by_target = {id(t): p for p, t in pairs if t is not None}
            metrics["objects"] += len(targets)
            metrics["located"] += len(by_target)
            metrics["extra_boxes"] += len(pairs) - len(by_target)
            metrics["count_absolute_error"] += abs(
                expected_counts[label] - predicted_counts[label]
            )
            if len(targets) >= 2:
                metrics["multi_fruit_photos"] += 1
                metrics["multi_fruit_all_boxes_correct"] += (
                    len(by_target) == len(targets) == len(pairs)
                )
            for t in targets:
                if t["fraction"] == 1:
                    continue
                p = by_target.get(id(t))
                estimate = p.get("fraction", 1) if p is not None else None
                cut_matches.append(
                    {
                        "file": row["original"],
                        "class": label,
                        "expected": t["fraction"],
                        "predicted": estimate,
                    }
                )
                metrics["physically_cut"] += 1
                metrics["cuts_located"] += p is not None
                metrics["cuts_located_with_exact_fraction"] += estimate == t["fraction"]
    if evaluated == 0:
        raise ValueError("В индексе отсутствуют оригиналы с разметкой val")
    return {
        "config": detector.config,
        "validation_photos": evaluated,
        "mean_abs_total_count_error_per_photo": total_error / evaluated,
        "mean_abs_count_error_per_photo_class": sum(
            t["count_absolute_error"] for t in totals.values()
        )
        / (evaluated * len(CLASSES)),
        "classes": totals,
        "heldout_cut_objects": cut_matches,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/app.json"))
    parser.add_argument("--gallery", type=Path, default=Path("photo-examples/training"))
    parser.add_argument(
        "--output", type=Path, default=Path("reports/public-portions.json")
    )
    args = parser.parse_args()
    write(args.output, score(args.config, args.gallery))
    print(args.output)
