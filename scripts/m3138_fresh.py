"""Generate the independent-time replay before opening the annotations."""

from pathlib import Path

import numpy as np

from scripts.m310_report import write
from scripts.m3138_portable import combine, export, prepare, score
from scripts.m3138_regions import DEST, digest, rows

VIDEOS = {
    Path(p): sha
    for sha, p in (
        line.split()
        for line in Path("docs/m3138-extra.sha256").read_text().splitlines()
    )
    if p.endswith(".mp4")
}


def run():
    for path, sha in VIDEOS.items():
        if digest(path) != sha:
            raise ValueError(path)
        m = path.stem
        cache = DEST / f"fresh-{m}.npy"
        f = (
            np.load(cache)
            if cache.exists()
            else prepare(path, rows(DEST / f"base-{m}.csv"))
        )
        x, p = score(f, DEST / "local.npz")
        write(DEST / f"M3138_{m}.csv", export(x, p, combine(x, p)))


if __name__ == "__main__":
    run()
