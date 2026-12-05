"""Дополнительные плоды: YOLO-World находит рамки, SigLIP уточняет вид фрукта."""

import numpy as np
from ultralytics import YOLOWorld

from app.portions import encode_images
from app.tiles import iou


class ExtraFruitDetector:
    def __init__(self, weights, references, vision):
        self.model = YOLOWorld(str(weights))
        self.vision = vision
        with np.load(references) as data:
            self.visual = data["visual"]
            self.ids = data["class_ids"]
            self.labels = data["labels"]
            self.portions = data["portions"]

    def extend(self, image, detections, classes):
        result = self.model.predict(
            image, imgsz=640, device="cpu", conf=0.12, agnostic_nms=True, verbose=False
        )[0]
        candidates = [
            (box.xyxy[0].tolist(), float(box.conf.item())) for box in result.boxes
        ]
        # На тесном крупном плане основной YOLO иногда даёт лучшую рамку.
        for item in detections:
            if all(iou(item["bbox"], bounds) < 0.6 for bounds, _ in candidates):
                candidates.append((item["bbox"], item["confidence"]))
        for start in range(0, len(candidates), 8):
            group = candidates[start : start + 8]
            crops = [image.crop(tuple(map(round, bounds))) for bounds, _ in group]
            for (bounds, confidence), vector in zip(
                group, encode_images(self.vision, crops), strict=True
            ):
                scores = self.labels @ vector
                similarities = self.visual @ vector
                nearest = np.array(
                    [similarities[self.ids == i].max() for i in range(1, 8)]
                )
                # Близкие по виду цитрусы различаем по нескольким ракурсам из train.
                # На незнакомом фоне полагаемся на текстовые описания.
                if nearest.max() > 0.80:
                    scores[:7] += 0.5 * (nearest - nearest.mean())
                order = np.argsort(scores)
                cid = int(order[-1]) + 1
                if (
                    cid not in (5, 6, 7)
                    or scores[order[-1]] - scores[order[-2]] < 0.008
                ):
                    continue
                # Одна и та же оранжевая рамка могла прийти из обеих моделей.
                # Если уточнили вид, заменяем старую запись до подсчёта плодов.
                overlapping = [d for d in detections if iou(bounds, d["bbox"]) >= 0.45]
                if any(d["class_id"] >= 5 for d in overlapping):
                    continue
                for item in overlapping:
                    detections.remove(item)
                portions = self.portions[cid - 5] @ vector
                best = int(np.argmax(portions))
                uncertain = portions[best] - np.partition(portions, -2)[-2] < 0.025
                detections.append(
                    {
                        "class_id": cid,
                        "label": classes[cid],
                        "bbox": bounds,
                        "confidence": confidence,
                        "detector_source": "yolo_world_siglip",
                        "fraction": 1 if uncertain else (best + 1) / 4,
                        "fraction_source": "visual_estimate",
                        "review_fraction": bool(uncertain),
                    }
                )
