"""Describe compactness and relative motion. Work only with detector observations."""

import sys

import numpy as np

from scripts.m311_patches import ROOT, source


def features(yuv, context):
    # Compare the central highlight against an annulus and its surroundings.
    y = yuv[:, :1089].reshape(-1, 33, 33).astype("f")[:, ::2, ::2]
    uv = yuv[:, 1089:].reshape(-1, 2, 17, 17).astype("f")
    r = np.hypot(*np.mgrid[-8:9, -8:9])
    core = r <= 1
    bg = r >= 5
    center = y[:, core].mean(1)
    ring = y[:, bg]
    diff = y[:, None] - context
    rise = diff[:, :, core].mean(2).min(1)
    noise = np.abs(diff[:, :, bg]).mean((1, 2))
    contrast = center - ring.mean(1)
    light = ring > (ring.mean(1) + np.maximum(25, 0.57 * contrast))[:, None]
    green = ((uv[:, 0] < 138) & (uv[:, 1] < 125))[:, bg].mean(1)
    bright = y > (ring.mean(1) + np.maximum(25, 0.57 * contrast))[:, None, None]
    size = (bright & (r <= 4)).sum((1, 2))
    return np.c_[contrast, rise, noise, light.mean(1), green, size]


def run(m):
    _, _, _, marks = source(m)
    with np.load(ROOT / f"patches-{m}.npz") as z:
        np.testing.assert_equal(marks, z["marks"])
        y, c = z["yuv"], z["context"]
    x = np.concatenate(
        [features(y[i : i + 2048], c[i : i + 2048]) for i in range(0, len(y), 2048)]
    )
    np.savez(ROOT / f"evidence-{m}.npz", marks=marks, x=x)
    print(m, flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
