"""Install the portable v6 snapshot beside the repository's training scripts."""
import argparse
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

import yaml


def unpack(archive, destination):
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp, ZipFile(archive) as source:
        staging = Path(temp) / "dataset"
        rows = json.loads(source.read("split.json"))
        for row in rows:
            for field, directory in (("image", "images"), ("label", "labels")):
                relative = Path(row[field])
                if row["split"] not in ("train", "val") or relative.parts != (directory, row["split"], relative.name):
                    raise ValueError(f"Unexpected path: {relative}")
                target = staging / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read(str(relative)))
                row[field] = str(destination / relative)
        (staging / "split.json").write_text(json.dumps(rows))
        (staging / "coverage.json").write_bytes(source.read("coverage.json"))
        spec = yaml.safe_load(source.read("data.yaml"))
        spec["path"] = str(destination)
        (staging / "data.yaml").write_text(yaml.safe_dump(spec))
        staging.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    unpack(args.archive, args.destination)
