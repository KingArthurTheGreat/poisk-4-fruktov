"""Fetch the pinned public checkpoint or verify the local copy."""

import os
import tempfile
from pathlib import Path
from urllib.request import urlretrieve

from app.core import ROOT, sha

URL = "https://huggingface.co/Piyu12/fruit-veg-yolo11m-detector/resolve/82c9865261175e778ba5641cf8560b5d10439ec6/best.pt"
EXPECTED = "499ccee2169731363de26146d9989942c27f3849f64509e0b5190cbd1c679c19"


def download(target, url, expected):
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            candidate = Path(tmp) / "download.pt"
            urlretrieve(url, candidate)
            if sha(candidate) != expected:
                raise ValueError("Хеш загруженных весов не совпадает с исходным")
            os.replace(candidate, target)
    if sha(target) != expected:
        raise ValueError(f"{target}: хеш весов отличается от исходного")
    print(target, expected)


def main():
    download(ROOT / "models/fruit.pt", URL, EXPECTED)
    download(
        ROOT / "models/portion-vision.onnx",
        "https://huggingface.co/Xenova/siglip-base-patch16-224/resolve/4649052661e53c7000355844105f8a1792088239/onnx/vision_model_quantized.onnx",
        "ef14a954f3d57e1806666432bd9785004c1dc27100aa260eee0cb0f10a5de058",
    )


if __name__ == "__main__":
    main()
