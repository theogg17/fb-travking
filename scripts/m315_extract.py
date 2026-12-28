"""Read video only, using the frozen M3.14 coordinate system."""

import sys
from pathlib import Path

from scripts.m314_run import run

OUT = Path("runs/m315")


def extract(path, offset=0):
    OUT.mkdir(exist_ok=True, parents=True)
    name = path.stem + ("-90" if offset else "")
    if offset not in (0, 1500):
        raise ValueError(offset)
    run(path, feature_path=OUT / (name + ".npz"), offset=offset)


if __name__ == "__main__":
    extract(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0)
