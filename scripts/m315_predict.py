"""Portable panoramic research profile. Input is a fixed 4096x1080 MP4 at 25 Hz."""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from scripts.m313_track import people, prior
from scripts.m314_run import run as adapt
from scripts.m314_score import invert, write
from scripts.m315_model import choose
from scripts.m315_native import portable


def run(path, start, dest):
    if start < 0 or path.suffix.lower() != ".mp4":
        raise ValueError("expected mp4 and nonnegative start frame")
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory() as work:
        video = Path(work) / "panorama.mp4"
        video.symlink_to(path.resolve(strict=True))
        cache = Path(work) / "features.npz"
        adapt(video, feature_path=cache, offset=start - 750)
        with np.load(cache) as z:
            f = z["features"]
            xy = f[:, :, :2]
            ctx = prior(xy, people(z["people"], len(f)))
        ids = choose(xy, *portable(f), {"ctx": ctx, "final": np.full(len(f), -1)})[
            "safe"
        ]
        output = []
        for i, j in enumerate(ids):
            x, y = invert(xy[i, j], False) if j >= 0 else ("", "")
            output.append(
                {
                    "frame": i,
                    "source_frame": i + start,
                    "ms": i * 40,
                    "state": "observed" if j >= 0 else "unresolved",
                    "x_px": x,
                    "y_px": y,
                }
            )
        write(dest, output)
        print(dest, len(output), sum(ids >= 0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", default=0, type=int)
    args = parser.parse_args()
    run(args.video, args.start, args.output)
