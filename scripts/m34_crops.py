"""Native candidate crops. No reference or absolute position fed to classifier."""

from pathlib import Path

import numpy as np

from scripts.m3_color import VIDEO_HASH, digest, planes
from scripts.m33_temporal import load_inputs, rank, shortlist


def crops(channels, xy, top=320):
    blocks = []
    for j, plane in enumerate(channels):
        step = 2 if j else 1
        x, y = np.rint((xy - [0, top]) / step).astype(int).T
        offsets = np.arange(-24 // step, 24 // step)
        rows = (y[:, None, None] + offsets[None, :, None]).clip(0, plane.shape[0] - 1)
        cols = (x[:, None, None] + offsets[None, None, :]).clip(0, plane.shape[1] - 1)
        blocks.append(plane[rows, cols].reshape(len(x), -1))
    return np.hstack(blocks)


def run():
    root = Path("runs/m34")
    root.mkdir(parents=True, exist_ok=True)
    video = Path("data/117092.mp4")
    if digest(video) != VIDEO_HASH:
        raise ValueError("Wrong clip")
    a, b, people = load_inputs(
        Path("runs/m3"), Path("runs/m22-one-review/tracks.jsonl")
    )
    xy, s = shortlist(a, b, rank(a, b, people))
    np.savez(root / "input.npz", xy=xy, s=s)
    block = []
    for i, planes_i in enumerate(planes(video)):
        p = root / f"patch{i // 500:02}.npy"
        if p.exists():
            if i % 500 == 0:
                m = np.load(p, mmap_mode="r")
                if m.shape != (500, 28, 3456) or m.dtype != np.uint8:
                    raise ValueError("Invalid cache")
            continue
        block.append(crops(planes_i, xy[i]))
        if len(block) == 500:
            temp = p.with_suffix(".tmp.npy")
            np.save(temp, np.stack(block))
            temp.replace(p)
            block = []
            print(i, flush=True)
    if i != 5999:
        raise ValueError("Wrong length")


if __name__ == "__main__":
    run()
