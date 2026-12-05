"""Estimate physical fruit portions from individual YOLO crops using offline SigLIP."""

import numpy as np
from PIL import Image


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-8)


def session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def encode_images(vision, crops):
    pixels = np.stack(
        [
            np.asarray(
                crop.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC),
                dtype=np.float32,
            ).transpose(2, 0, 1)
            / 127.5
            - 1
            for crop in crops
        ]
    )
    (encoded,) = vision.run(["pooler_output"], {"pixel_values": pixels})
    return unit(encoded)


class PortionEstimator:
    def __init__(self, vision, reference):
        self.vision = session(vision)
        with np.load(reference) as weights:
            self.text = weights["text"]
            self.small_slices = weights.get("small_slices")
            self.background = weights.get("background")
            self.visual = weights["visual"]
            self.labels = weights["labels"]

    def scene_evidence(self, image):
        (vector,) = encode_images(self.vision, [image])
        scores = (self.text @ vector).max(axis=1)
        order = np.argsort(scores)
        background = (
            max(self.background @ vector) if self.background is not None else -1
        )
        strongest = scores[order[-1]]
        confident = strongest > max(scores[order[-2]], background) + 0.025
        return (int(order[-1]) + 1 if confident else None), float(
            background - strongest
        )

    def estimate(self, image, detections, background_margin=None):
        rejected = set()
        for start in range(0, len(detections), 8):
            group = detections[start : start + 8]
            crops = []
            for item in group:
                left, top, right, bottom = item["bbox"]
                crops.append(
                    image.crop(
                        (int(left), int(top), int(np.ceil(right)), int(np.ceil(bottom)))
                    )
                )
            for item, vector in zip(group, encode_images(self.vision, crops)):
                cid = item["class_id"] - 1
                scores = self.text[cid] @ vector
                if (
                    background_margin is not None
                    and self.background is not None
                    and max(self.background @ vector) > max(scores) + background_margin
                ):
                    rejected.add(id(item))
                    continue
                if self.small_slices is not None:
                    margin = float(self.small_slices[cid] @ vector - max(scores))
                    if margin > 0.008:
                        item.update(fraction=0.1, fraction_source="visual_estimate", review_fraction=margin < 0.025)
                        continue
                order = np.argsort(scores)
                best = int(order[-1]) + 1
                uncertain = scores[order[-1]] - scores[order[-2]] < 0.025
                # Supervised examples discriminate cut faces from intact fruit skins.
                whole_plausible = scores[3] >= max(scores) - 0.008
                if cid in (0, 3) and not (best == 3 and not uncertain):
                    available = self.labels[:, 0] == cid
                    sims = self.visual[available] @ vector
                    labels = self.labels[available, 1]
                    weighted = {
                        int(q): float(np.mean(np.sort(sims[labels == q])[-3:]))
                        for q in set(labels)
                    }
                    ranked = sorted(weighted, key=weighted.get, reverse=True)
                    best = ranked[0]
                    uncertain = weighted[best] - weighted[ranked[1]] < 0.015
                    whole_plausible = weighted[4] >= weighted[best] - 0.005
                elif uncertain:
                    # For a genuinely ambiguous cut prefer the supported half/whole descriptions.
                    comparison = [0, 1, 3]
                    best = comparison[int(np.argmax(scores[comparison]))] + 1
                # Соседний плод или край кадра может скрыть часть целого фрукта. Учитываем это, когда оценки долей близки.
                if best != 4 and uncertain and whole_plausible:
                    l, t, r, b = item["bbox"]
                    near_vertical_edge = l <= 2 or r >= image.width - 2
                    near_horizontal_edge = t <= 2 or b >= image.height - 2
                    if near_vertical_edge and near_horizontal_edge:
                        best = 4
                    area = max((r - l) * (b - t), 1)
                    for other in detections:
                        if other is item:
                            continue
                        x1, y1, x2, y2 = other["bbox"]
                        overlap = max(0, min(r, x2) - max(l, x1)) * max(
                            0, min(b, y2) - max(t, y1)
                        )
                        if overlap / area >= 0.22:
                            best = 4
                            break
                item["fraction"] = best / 4
                item["fraction_source"] = "visual_estimate"
                item["review_fraction"] = bool(uncertain)
        if rejected:
            detections[:] = [d for d in detections if id(d) not in rejected]
