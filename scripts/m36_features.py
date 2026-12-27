"""Scale-normalized local appearance and symmetric motion descriptors."""

import sys
from pathlib import Path

import numpy as np

from scripts.m34_visual import batches, features
from scripts.m35_extract import profile

ROOT = Path("runs/m36")
TRAIN = ("118575", "118576")
DEV = ("117092", "117093", "132877")
TEST = "128057"


def blocks(m):
    if m == "117092":
        yield from batches(m)
        return
    for i in range(12):
        with np.load(Path("runs/m34") / m / f"{i:02}.npz") as z:
            yield z["xy"], z["s"], z["patch"]


def visual(p):
    f = features(p)
    contrast = np.maximum(f[:, ::5][:, :8].max(1), 15)
    y = p[:, :2304].reshape(-1, 48, 48).astype("f")
    c = y[:, 23:26, 23:26].mean((1, 2))
    # Local clutter and radial shape, invariant to overall lighting.
    result = [f / contrast[:, None]]
    for r in (5, 10, 18):
        a = y[:, 24 - r : 25 + r, 24 - r : 25 + r]
        bright = a >= (c - 0.35 * contrast)[:, None, None]
        result.extend(
            [bright.mean((1, 2))[:, None], ((c - a.mean((1, 2))) / contrast)[:, None]]
        )
    return np.column_stack(result).astype("f")


def motion(x, ok, f):
    n, k = ok.shape
    x = x.astype("f")
    out = np.zeros((n, k, 4, 6), "f")
    for lag in range(1, 5):
        for lo in range(lag, n - lag, 128):
            t = np.arange(lo, min(n - lag, lo + 128))
            # All feasible edges, then find the best constant-speed continuation.
            diff = x[t, :, None] - x[t - lag, None, :]
            d2 = (diff**2).sum(-1)
            i, j, h = np.where(
                (d2 < (34 * lag) ** 2) & ok[t, :, None] & ok[t - lag, None, :]
            )
            t = t[i]
            vel = diff[i, j, h]
            error = ((x[t + lag] - x[t, j, None] - vel[:, None]) ** 2).sum(-1)
            error[~ok[t + lag]] = 1e8
            l = error.argmin(1)
            err = np.sqrt(error[np.arange(len(l)), l])
            speed = np.sqrt(d2[i, j, h]) / lag
            q = np.exp(-0.5 * (err / (1.8 + lag * 0.55)) ** 2)
            moving = q * np.clip(speed / 2, 0, 1)
            a = f[t, j, :40:5]
            change = np.abs(f[t - lag, h, :40:5] - a) + np.abs(f[t + lag, l, :40:5] - a)
            sim = np.exp(-change.mean(1) * 3)
            for v, values in enumerate(
                [
                    q,
                    moving,
                    moving * sim,
                    q * sim,
                    q * (speed < 1),
                    moving * np.clip(speed / 12, 0, 1),
                ]
            ):
                np.maximum.at(out[:, :, lag - 1, v], (t, j), values)
    return np.concatenate(
        [out.reshape(n, k, -1), out.mean(2), out.min(2), out.max(2)], 2
    )


def run(m):
    if m not in (*TRAIN, *DEV, TEST, "118577", "118578", "128058", "132831"):
        raise ValueError(m)
    ROOT.mkdir(exist_ok=True, parents=True)
    values = []
    for x, s, p in blocks(m):
        values.append((x, s, visual(p.reshape(-1, 3456)).reshape(*s.shape, -1)))
    x, s, f = map(np.concatenate, zip(*values))
    if x.shape != (profile(m)[1], 28, 2):
        raise ValueError("Incomplete clip")
    ok = (s > -900) & (x[:, :, 0] > 0)
    ctx = motion(x, ok, f)
    tmp = ROOT / f"{m}.tmp.npz"
    np.savez(tmp, x=x, ok=ok, f=f, ctx=ctx)
    tmp.replace(ROOT / f"{m}.npz")
    print(m, flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
