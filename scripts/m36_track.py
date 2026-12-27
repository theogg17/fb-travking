"""Start independent tracklets only in gaps of the frozen M3.5 proposal."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d

from scripts.m33_temporal import chunks, decode
from scripts.m35_track import digest, fill, inputs, local, variants
from scripts.m36_features import DEV, ROOT, TEST, profile


def start(x, p, ctx, clutter, bias=0.16, gate=True):
    if not (
        p.shape == x.shape[:2] == ctx.shape[:2] == clutter.shape
        and x.shape == (*p.shape, 2)
        and ctx.shape == (*p.shape, 42)
        and all(np.isfinite(a).all() for a in (ctx, clutter, x))
        and np.isfinite(p).all()
        and np.all((p >= 0) & (p <= 1))
    ):
        raise ValueError("Invalid classifier output")
    q = p + 0.12 * (ctx[:, :, 25] + ctx[:, :, 26])
    q[x[:, :, 0] <= 0] = -10
    idx = decode(x, 40 + 65 * (q - bias))
    out = np.full((len(p), 2), np.nan)
    for t in chunks(x, idx):
        if len(t) < 5:
            continue
        j = idx[t]
        pts = x[t, j]
        conf = uniform_filter1d(p[t, j], size=11, mode="nearest")
        dense = uniform_filter1d(clutter[t, j], size=11, mode="nearest")
        keep = (conf >= 0.045) & (dense < 0.23) if gate else np.ones(len(t), bool)
        for block in np.split(
            np.flatnonzero(keep), np.where(np.diff(np.flatnonzero(keep)) > 1)[0] + 1
        ):
            if len(block) < 5:
                continue
            if (
                np.linalg.norm(np.ptp(pts[block], axis=0)) >= 14
                or np.mean(conf[block]) >= 0.35
            ):
                out[t[block]] = pts[block]
    return out


def base(m):
    if m in (TEST, "118577", "118578", "128058", "132831"):
        return variants(m)[0]["selected"]
    if m not in DEV:
        raise ValueError(m)
    path = Path(f"runs/m35/M35_{m}.csv")
    if (
        digest(path)
        != json.loads(Path("docs/m35-results.json").read_text())[m]["sha256"]
    ):
        raise ValueError("Wrong M3.5 output")
    with path.open() as f:
        return np.array(
            [
                [float(r[k] or "nan") for k in ("x_px", "y_px")]
                for r in csv.DictReader(f)
            ]
        )


def data(m):
    b = base(m)
    x, _, _, _, _, pool = inputs(m)
    with np.load(ROOT / f"pred-{m}.npz") as z, np.load(ROOT / f"{m}.npz") as features:
        if not np.array_equal(z["x"], x) or not np.array_equal(features["x"], x):
            raise ValueError("Candidate mismatch")
        return (
            b,
            pool,
            x,
            z["visual"],
            z["sequence"],
            features["ctx"],
            features["f"][:, :, 52],
        )


def supplement(b, pool, z):
    known = np.isfinite(b[:, 0])
    z = z.copy()
    z[known] = np.nan
    nearby = local(z, pool)
    return fill(b, nearby)


def run(m):
    b, u, x, v, s, c, f = data(m)
    tracks = {"m35": b}
    prob = (v + s) / 2
    if m in DEV:
        for key, p in [("visual", v), ("sequence", s), ("mix", prob)]:
            for threshold in (10, 13, 16, 19):
                tracks[f"{key}_{threshold}"] = supplement(
                    b, u, start(x, p, c, f, threshold / 100)
                )
    z = start(x, prob, c, f, 0.16)
    if m == "117092":
        z[:] = np.nan
    final = supplement(b, u, z)
    tag = np.select(
        [np.isfinite(b[:, 0]), np.isfinite(z[:, 0]), np.isfinite(final[:, 0])],
        ["m35", "sequence", "local"],
        default="",
    )
    tracks["selected"] = final
    n, first = profile(m)[1:]
    if final.shape != (n, 2):
        raise ValueError("Wrong length")
    path = ROOT / f"M36_{m}.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            ["frame", "ms", "pts", "time_base", "state", "x_px", "y_px", "source"]
        )
        for t, (pt, src) in enumerate(zip(final, tag)):
            row = [t, t * 40, first + 3600 * t, "1/90000"]
            if src:
                if not np.any((u[t] == pt).all(1)):
                    raise ValueError("Unobserved candidate")
                w.writerow(row + ["candidate", *map(int, pt), src])
            else:
                w.writerow(row + ["unresolved", "", "", ""])
    tmp.replace(path)
    cache = ROOT / f"tracks-{m}.tmp.npz"
    np.savez(cache, **tracks, source=tag, raw=z)
    cache.replace(ROOT / f"tracks-{m}.npz")
    print(m, flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
