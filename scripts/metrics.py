"""Class-aware one-to-one matching and interpolated AP for the local protocol."""

import json
import time
from pathlib import Path

import numpy as np

from app.core import CLASSES, counts, decode, scene_classes
from app.tiles import iou
from scripts.batch import hardware
from scripts.dataset import read_labels


def matched_objects(pred, truth, cid, threshold):
    # Каждую эталонную рамку можно засчитать только один раз. Первой её получает самая уверенная подходящая детекция.
    remaining = [obj for obj in truth if obj["class_id"] == cid]
    accepted = sorted(
        (p for p in pred if p["class_id"] == cid), key=lambda p: -p["confidence"]
    )
    for detection in accepted:
        score, index = max(
            (
                (iou(detection["bbox"], obj["bbox"]), i)
                for i, obj in enumerate(remaining)
            ),
            default=(0, -1),
        )
        yield detection, remaining.pop(index) if score >= threshold else None


def match(pred, truth, cid, threshold):
    return [
        (detection["confidence"], int(target is not None))
        for detection, target in matched_objects(pred, truth, cid, threshold)
    ]


def average_precision(matches, support):
    if not matches or not support:
        return 0.0
    ordered = sorted(matches, key=lambda pair: -pair[0])
    hits = np.cumsum([flag for _, flag in ordered])
    recall = hits / support
    precision = hits / np.arange(1, len(ordered) + 1)
    # Для каждой полноты берём лучшую точность, достигнутую при такой же или большей полноте.
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, np.arange(101) / 100)
    return float(np.append(envelope, 0)[indices].mean())


def summarize(frames, confidence, labels=CLASSES):
    classes = {}
    for cid, label in labels.items():
        support = sum(t["class_id"] == cid for f in frames for t in f["truth"])
        aps = []
        for percent in range(50, 100, 5):
            matches = [
                pair
                for f in frames
                for pair in match(f["predictions"], f["truth"], cid, percent / 100)
            ]
            aps.append(average_precision(matches, support))
            if percent == 50:
                flags = [ok for score, ok in matches if score >= confidence]
                tp = sum(flags)
                fp, fn = len(flags) - tp, support - tp
                classes[label] = {
                    "support": support,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "precision": tp / max(tp + fp, 1),
                    "recall": tp / max(support, 1),
                    "f1": 2 * tp / max(2 * tp + fp + fn, 1),
                }
        classes[label].update(ap50=aps[0], ap50_95=float(np.mean(aps)))
    # Ошибки классов могут компенсировать друг друга в общем количестве. Сохраняем обе оценки.
    absolute_errors, total_errors = [], []
    for f in frames:
        working = [p for p in f["predictions"] if p["confidence"] >= confidence]
        pc, tc = counts(working, labels), counts(f["truth"], labels)
        absolute_errors.extend(abs(pc[c] - tc[c]) for c in pc)
        total_errors.append(abs(sum(pc.values()) - sum(tc.values())))

    def mean_class(key):
        return float(np.mean([m[key] for m in classes.values()]))

    return {
        "classes": classes,
        "macro_f1": mean_class("f1"),
        "mAP50": mean_class("ap50"),
        "mAP50_95": mean_class("ap50_95"),
        "mae_photo_class": float(np.mean(absolute_errors)),
        "mae_total_photo": float(np.mean(total_errors)),
    }


def evaluate(manifest, detector, select=False):
    labels = scene_classes(detector.config)
    path = Path(manifest)
    rows = [
        r
        for r in json.loads(path.read_text())
        if r["split"] == "val" and r["source"] == "own" and (labels != CLASSES or r["eligible"] is True)
    ]
    if not rows:
        raise ValueError("Нет собственных зачётных val-кадров")
    frames, elapsed = [], 0
    for row in rows:
        start = time.perf_counter()
        image = decode((path.parent / row["image"]).read_bytes())
        pred = detector.predict(image, threshold=0.001)
        elapsed += time.perf_counter() - start
        truth = []
        boxes = read_labels(path.parent / row["label"], len(labels))
        fractions = row.get("fractions", [1] * len(boxes))
        for (cid, x, y, w, h), fraction in zip(boxes, fractions, strict=True):
            truth.append(
                {
                    "class_id": cid + 1,
                    "fraction": fraction,
                    "bbox": [
                        (x - w / 2) * image.width,
                        (y - h / 2) * image.height,
                        (x + w / 2) * image.width,
                        (y + h / 2) * image.height,
                    ],
                }
            )
        frames.append(
            {
                "image": row["image"],
                "group": row["group"],
                "truth": truth,
                "predictions": pred,
            }
        )
    conf = detector.config["confidence"]
    sweep = {}
    if select:
        # Match once, then scan thresholds. Lower-confidence predictions are visited last.
        totals = {
            cid: sum(t["class_id"] == cid for f in frames for t in f["truth"])
            for cid, name in labels.items()
        }
        matches = {
            cid: [
                pair
                for f in frames
                for pair in match(f["predictions"], f["truth"], cid, 0.5)
            ]
            for cid in labels
        }
        for threshold in sorted({i / 100 for i in range(5, 100, 5)} | {conf}):
            f1 = []
            for cid in labels:
                flags = [flag for score, flag in matches[cid] if score >= threshold]
                f1.append(2 * sum(flags) / max(len(flags) + totals[cid], 1))
            sweep[threshold] = float(np.mean(f1))
        conf = max(sweep, key=lambda value: (sweep[value], -abs(value - conf), value))
    return dict(
        dataset=str(path),
        photos=len(frames),
        config=dict(detector.config, confidence=conf),
        **summarize(frames, conf, labels),
        elapsed_seconds=elapsed,
        photos_per_second=len(frames) / elapsed,
        hardware=hardware(),
        threshold_sweep=sweep,
        prediction_floor=0.001,
        frames=frames,
        protocol="Greedy by confidence per class; IoU >= threshold, 101-point interpolated AP, max_det=300, absent classes AP=0.",
    )
