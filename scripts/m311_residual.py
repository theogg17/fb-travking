"""Test whether motion near a path is explained by the moving highlight itself."""

import sys

import numpy as np

from scripts.m311_patches import ROOT, source


def residual(p, ev, yuv, context):
    # Remove disks at the predicted old/current/new positions. A patch on a
    # moving player typically retains a larger moving area beyond those disks.
    t = p[:, 1]
    idx = np.arange(len(p))
    pos = []
    for dt in (-4, 4):
        a = idx.copy()
        for _ in range(4):
            b = (a + np.sign(dt)).clip(0, len(p) - 1)
            a = np.where(
                (p[b, 0] == p[idx, 0]) & (abs(t[b] - t - dt) < abs(t[a] - t - dt)), b, a
            )
        pos.append(
            (p[a, 2:4] - p[:, 2:4]) * (dt / np.where(a == idx, 1, t[a] - t))[:, None]
        )
    pred = np.stack(pos, axis=1)
    yy, xx = np.mgrid[-16:17:2, -16:17:2]
    out = []
    for i in range(0, len(p), 1024):
        j = slice(i, min(len(p), i + 1024))
        y = yuv[j, :1089].reshape(-1, 33, 33)[:, ::2, ::2].astype("f")
        d = np.abs(y[:, None] - context[j])
        dx, dy = pred[j].transpose(2, 0, 1)[:, :, :, None, None]
        radius = (np.sqrt(ev[j, 5] / np.pi) * 2 + 4).clip(7, 12)[:, None, None, None]
        mask = ((xx - dx) ** 2 + (yy - dy) ** 2 > radius**2) & (
            xx**2 + yy**2 > radius**2
        )
        out.append(
            ((d > 27) & mask).sum((1, 2, 3)) / np.maximum(1, mask.sum((1, 2, 3)))
        )
    return np.concatenate(out) if out else np.zeros(0)


def run(m):
    _, _, p, marks = source(m)
    with (
        np.load(ROOT / f"patches-{m}.npz") as z,
        np.load(ROOT / f"evidence-{m}.npz") as e,
    ):
        np.testing.assert_equal(marks, z["marks"])
        np.testing.assert_equal(marks, e["marks"])
        r = residual(p, e["x"], z["yuv"], z["context"])
    np.save(ROOT / f"residual-{m}.npy", r)
    print(m, flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
