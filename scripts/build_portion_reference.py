"""Build the offline SigLIP portion references from prompts and reviewed training crops."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from app.core import CLASSES, ROOT
from app.portions import encode_images, session, unit

TEXT = [
    [
        "a quarter of a {f}, a single wedge cut from the fruit",
        "a small {f} wedge with two flat cut faces, one quarter of the fruit",
    ],
    [
        "one half of a {f}, cut in two, with the flat cross section facing the camera",
        "a {f} half showing its cut flesh, one of two equal halves",
    ],
    [
        "three quarters of one {f} with a quarter wedge cut out, the large remaining piece",
        "a mostly intact {f} with a large notch removed, showing flesh in the notch",
    ],
    [
        "one whole uncut {f}, with intact skin",
        "a whole {f}, partially hidden behind other fruit",
        "a close-up of a single intact {f} in a group of overlapping fruit",
    ],
]
WHOLE = {
    "apple": [
        1,
        2,
        4,
        9,
        10,
        14,
        16,
        17,
        21,
        26,
        28,
        30,
        35,
        39,
        43,
        47,
        50,
        53,
        56,
        60,
        62,
    ],
    "orange": [
        3,
        4,
        5,
        6,
        12,
        14,
        15,
        16,
        17,
        20,
        24,
        28,
        32,
        34,
        41,
        44,
        46,
        52,
        55,
        57,
        65,
        68,
        72,
        73,
        75,
    ],
    "banana": [
        1,
        3,
        5,
        6,
        10,
        12,
        17,
        20,
        21,
        22,
        23,
        24,
        26,
        29,
        30,
        34,
        36,
        37,
        44,
        49,
        50,
        51,
        55,
        66,
    ],
}


def main(model_dir, inputs, out):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.enable_padding(length=64, pad_id=1, pad_token="</s>")
    text_model = session(model_dir / "text_model_quantized.onnx")
    vision = session(model_dir / "vision_model_quantized.onnx")
    prompts = []
    for fruit in CLASSES.values():
        fruit_prompts = []
        for templates in TEXT:
            ids = [
                e.ids
                for e in tokenizer.encode_batch([s.format(f=fruit) for s in templates])
            ]
            (vectors,) = text_model.run(
                ["pooler_output"], {"input_ids": np.asarray(ids, dtype=np.int64)}
            )
            fruit_prompts.append(unit(unit(vectors).mean(axis=0)))
        prompts.append(fruit_prompts)
    background_descriptions = [
        "a vehicle, car, truck or bus on a public street",
        "a person wearing clothing and shoes",
        "an empty plate, mug, cup or kitchen utensil",
        "a table, surface, wall or furniture with no food",
        "a plastic object or package",
    ]
    background_tokens = tokenizer.encode_batch(background_descriptions)
    (background,) = text_model.run(
        ["pooler_output"],
        {"input_ids": np.array([t.ids for t in background_tokens], dtype=np.int64)},
    )
    reviewed = json.loads((ROOT / "data/portions/reviewed.json").read_text())
    images, targets, names = [], [], []

    def add(im, cid, quarters, name):
        images.append(im.copy())
        targets.append((cid, quarters))
        names.append(name)
        # One photometric variant per reference for adverse shooting conditions.
        blurred = im.filter(ImageFilter.GaussianBlur(radius=max(1, min(im.size) / 100)))
        images.append(blurred.point(lambda v: round(v * 0.56)))
        targets.append((cid, quarters))
        names.append(name + "-dark-blur")

    for f in sorted(
        (inputs / "fruit-images-for-object-detection/train_zip/train").glob("*.xml")
    ):
        name, number = f.stem.split("_")
        if name not in WHOLE or f.stem == "orange_51":
            continue
        cid = list(CLASSES.values()).index(name)
        im = Image.open(f.with_suffix(".jpg")).convert("RGB")
        if int(number) in WHOLE[name] or f.stem in reviewed["existing"]:
            for i, obj in enumerate(ET.parse(f).findall("object")):
                if obj.findtext("name") != name:
                    continue
                xyxy = [
                    int(obj.findtext("bndbox/" + a))
                    for a in ("xmin", "ymin", "xmax", "ymax")
                ]
                q = int(4 * reviewed["existing"].get(f.stem, {}).get(str(i), 1))
                add(im.crop(xyxy), cid, q, f"{f.stem}-{i}")
        for i, piece in enumerate(reviewed["additional_boxes"].get(f.stem, [])):
            xyxy = [round(v * n) for v, n in zip(piece["xyxy"], im.size * 2)]
            add(im.crop(xyxy), cid, int(piece["fraction"] * 4), f"{f.stem}-piece-{i}")
    from app.photo_files import marked_image

    pairs = ROOT / "photo-examples/portion-reference"
    for folder in ("raw", "marked"):
        (pairs / folder).mkdir(parents=True, exist_ok=True)
    records = []
    for im, name, (cid, q) in zip(images, names, targets, strict=True):
        im.save(pairs / "raw" / (name + ".png"))
        target = {
            "label": CLASSES[cid + 1],
            "bbox": [0, 0, im.width - 1, im.height - 1],
            "fraction": q / 4,
        }
        marked_image(im, [target]).save(pairs / "marked" / (name + ".jpg"), quality=92)
        records.append(
            {
                "crop": name,
                "label": target["label"],
                "fraction": q / 4,
                "raw": "raw/" + name + ".png",
                "marked": "marked/" + name + ".jpg",
            }
        )
    (pairs / "index.json").write_text(json.dumps(records, indent=2))
    vectors = []
    for index in range(0, len(images), 8):
        vectors.extend(encode_images(vision, images[index : index + 8]))
    np.savez_compressed(
        out,
        text=np.asarray(prompts, np.float32),
        background=unit(background),
        visual=np.asarray(vectors, np.float32),
        labels=np.asarray(targets, np.int8),
        sources=np.asarray(names),
    )
    print(
        len(vectors), "visual references", hashlib.sha256(out.read_bytes()).hexdigest()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_dir", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    main(a.model_dir, a.inputs, a.output)
