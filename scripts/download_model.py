"""Fetch the pinned public checkpoint or verify the local copy."""

import os
import tempfile
from pathlib import Path
from urllib.request import urlretrieve

from app.core import ROOT, sha

URL = "https://huggingface.co/Piyu12/fruit-veg-yolo11m-detector/resolve/82c9865261175e778ba5641cf8560b5d10439ec6/best.pt"
EXPECTED = "499ccee2169731363de26146d9989942c27f3849f64509e0b5190cbd1c679c19"


def main():
    target = ROOT / "models/fruit.pt"
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            candidate = Path(tmp) / "download.pt"
            urlretrieve(URL, candidate)
            if sha(candidate) != EXPECTED:
                raise ValueError("Хеш загруженных весов не совпадает с исходным")
            os.replace(candidate, target)
    if sha(target) != EXPECTED:
        raise ValueError(f"{target}: хеш весов отличается от исходного")
    print(target, EXPECTED)


if __name__ == "__main__":
    main()
