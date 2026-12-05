"""Refine crowded scenes with overlapping crops and a single owner for each center."""


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union else 0


def refine(image, base, active, hint, predict):
    if not active or min(image.size) < 250:
        return base
    # Higher resolution separates neighboring fruits in a single tight bunch.
    if hint in active:
        (larger,) = predict([image], {hint}, 480)
        if len(larger) >= 5:
            if len(larger) >= 15:
                (larger,) = predict([image], {hint}, 640)
            base = [d for d in base if d["label"] != hint] + larger
    proposals = {name: [] for name in active}
    width, height = image.size
    for grid in (2, 3):
        windows, crops = [], []
        for iy in range(grid):
            for ix in range(grid):
                left = max(0, round((ix - 0.22) * width / grid))
                top = max(0, round((iy - 0.22) * height / grid))
                right = min(width, round((ix + 1.22) * width / grid))
                bottom = min(height, round((iy + 1.22) * height / grid))
                windows.append((ix, iy, left, top, right, bottom))
                crops.append(image.crop((left, top, right, bottom)))
        for win, detections in zip(windows, predict(crops, active), strict=True):
            ix, iy, left, top, right, bottom = win
            for d in detections:
                x1, y1, x2, y2 = d["bbox"]
                cx, cy = left + (x1 + x2) / 2, top + (y1 + y2) / 2
                # Окна перекрываются. Плод оставляем за ячейкой, в которую попал центр его рамки.
                if int(cx * grid / width) != ix or int(cy * grid / height) != iy:
                    continue
                if (
                    (left and x1 < 2)
                    or (top and y1 < 2)
                    or (right < width and x2 > right - left - 2)
                    or (bottom < height and y2 > bottom - top - 2)
                ):
                    continue
                if (x2 - x1) * (y2 - y1) > width * height * 0.12:
                    continue
                proposals[d["label"]].append(
                    dict(d, bbox=[left + x1, top + y1, left + x2, top + y2])
                )
    result = list(base)
    for name, candidates in proposals.items():
        existing = [d for d in base if d["label"] == name]
        extras = []
        for d in sorted(candidates, key=lambda item: -item["confidence"]):
            if d["confidence"] >= 0.27 and all(
                iou(d["bbox"], p["bbox"]) < 0.38 for p in existing + extras
            ):
                extras.append(d)
        # Isolated fruit can look like further fruit when cropped very closely.
        if len(extras) >= 6 and len(extras) + len(existing) >= 10:
            result.extend(extras)
    return result
