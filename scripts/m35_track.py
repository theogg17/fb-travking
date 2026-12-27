"""Conservative supplements to frozen M3.4 observations. Offline only."""

import csv
import itertools
import json
from pathlib import Path

import numpy as np

from scripts.m33_temporal import chunks, decode, support
from scripts.m34_report import digest, external_track, read_track
from scripts.m35_extract import ROOT, profile
from scripts.m35_model import read

MATCHES = ("117092", "117093", "132877")


def baseline(m):
    keys = ["fusion_paths_27", "fusion_paths_12"]
    if m in ("132877", "128057", "118577", "118578", "128058", "132831"):
        with np.load(ROOT / f"base-{m}.npz") as z:
            return z["xy"], *[z[k] for k in keys]
    tracks = []
    for k in keys:
        path = Path("runs/m34/frozen") / m / f"{k}.csv"
        if (
            digest(path)
            != json.loads(Path("docs/m34-results.json").read_text())[m]["methods"][k][
                "sha256"
            ]
        ):
            raise ValueError("Wrong M3.4")
        tracks.append((read_track if m == "117092" else external_track)(path))
    return np.load(f"runs/m34/features-{m}.npz")["xy"], *tracks


def paths(obs, p, bias=0):
    x = obs[:, :, :2].astype(float)
    ix, iy = (x // 6).astype(int).transpose(2, 0, 1)
    grid = np.zeros((320, 690), int)
    np.add.at(grid, (iy, ix), 1)
    repeat = grid[iy, ix]
    base = obs[:, :, 2]
    motion = np.clip(obs[:, :, 3] / 95, 0, 1)
    q = 1.5 * (p - 0.55) + np.clip((base - 75) / 35, -1, 1) + 0.45 * motion
    q[(ix == 0) | (repeat > 180)] = -99
    order = np.argsort(-q, axis=1)[:, :14]
    a = np.arange(len(q))[:, None]
    x, q = x[a, order], q[a, order]
    coh = support(x, np.where(q > -5, 60.0, -999.0), 2)
    score = 40 + 20 * (q + 1.65 * coh - 1.45 - bias)
    idx = decode(x, score)
    pred = np.full((len(x), 2), np.nan)
    for t in chunks(x, idx):
        if len(t) >= 6:
            pred[t] = x[t, idx[t]]
    return pred


def fill(base, extra):
    out = base.copy()
    take = ~np.isfinite(out[:, 0])
    out[take] = extra[take]
    return out


def local(track, pool):
    out = track.copy()
    seen = np.flatnonzero(np.isfinite(track[:, 0]))
    for a, b in itertools.pairwise(seen):
        if 1 < b - a <= 7 and np.linalg.norm(track[b] - track[a]) <= 30 * (b - a):
            for i in range(a + 1, b):
                point = track[a] + (track[b] - track[a]) * (i - a) / (b - a)
                dist = np.linalg.norm(pool[i] - point, axis=1)
                j = dist.argmin()
                if dist[j] <= 5 and pool[i, j, 0] > 0:
                    out[i] = pool[i, j]
    for direction in (-1, 1):
        for i in seen:
            t = i - direction * np.arange(4)
            if min(t) < 0 or max(t) >= len(track) or not np.isfinite(track[t]).all():
                continue
            velocity = (track[i] - track[t[-1]]) / 3
            if (
                np.linalg.norm(velocity) > 30
                or np.max(np.linalg.norm(np.diff(track[t], axis=0) + velocity, axis=1))
                > 4
            ):
                continue
            for k in range(1, 5):
                j = i + direction * k
                if j < 0 or j >= len(track) or np.isfinite(out[j, 0]):
                    break
                dist = np.linalg.norm(pool[j] - track[i] - k * velocity, axis=1)
                best = dist.argmin()
                if dist[best] > 4 or pool[j, best, 0] <= 0:
                    break
                out[j] = pool[j, best]
    return out


def inputs(m):
    x, base, weak = baseline(m)
    with np.load(ROOT / f"visual-{m}.npz") as z:
        obs, p = z["obs"], z["p"]
    pool = read(m, ["pool"])[0]
    return x, base, weak, obs, p, np.concatenate([x, obs[:, :, :2], pool[:, :, :2]], 1)


def stationary(track, pool):
    """Only return observed peaks. Require a later nearby moving track."""
    cells = pool.astype(int) // 3
    keys = (cells[:, :, 0] * 2000 + cells[:, :, 1]).ravel()
    order = np.argsort(keys, kind="stable")
    v = keys[order]
    t = order // pool.shape[1]
    bounds = np.r_[0, np.flatnonzero((np.diff(v) != 0) | (np.diff(t) > 50)) + 1, len(v)]
    long = np.diff(bounds) > 70
    out = track.copy()
    votes = np.zeros(len(track), int)
    for l, r in zip(bounds[:-1][long], bounds[1:][long]):
        s, e = t[l], t[r - 1]
        if (
            not v[l]
            or s < 50
            or e > len(track) - 50
            or e - s > 600
            or np.isfinite(track[s : e + 1, 0]).any()
        ):
            continue
        ts, first = np.unique(t[l:r], return_index=True)
        if len(ts) < 0.6 * (e - s + 1):
            continue
        count = np.searchsorted(v, v[l], side="right") - np.searchsorted(v, v[l])
        if count > 1.3 * (r - l):
            continue
        pts = pool[ts, order[l + first] % pool.shape[1]]
        near = track[e + 1 : e + 101]
        if (np.linalg.norm(near - np.median(pts, axis=0), axis=1) < 60).sum() < 3:
            continue
        out[ts] = pts
        votes[ts] += 1
    out[votes > 1] = np.nan
    return out


def variants(m):
    x, b, w, o, p, u = inputs(m)
    if not (
        len(x) == len(o) == len(b) == len(w) == profile(m)[1]
        and np.isfinite(p).all()
        and ((p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("Invalid input")
    z = paths(o, p, 0.3)
    d = local(b, u)
    mixed = local(fill(b, z), u)
    primary = d if m == "117092" else mixed
    final = stationary(primary, u[:, x.shape[1] :])
    tag = np.full(len(b), "", dtype="U16")
    for k, tr in [
        ("m34", b),
        ("multi", z if m != "117092" else b),
        ("local", primary),
        ("stationary", final),
    ]:
        tag[(tag == "") & np.isfinite(tr[:, 0])] = k
    return {
        "m34": b,
        "relaxed": w,
        "local": d,
        "multi_local": mixed,
        "selected": final,
    }, tag


def export(m, track, tag):
    _, n, first = profile(m)
    if track.shape != (n, 2) or len(tag) != n:
        raise ValueError("Wrong length")
    path = ROOT / f"M35_{m}.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["frame", "ms", "pts", "time_base", "state", "x_px", "y_px", "source"]
        )
        for i, ((x, y), source) in enumerate(zip(track, tag)):
            if source:
                width, height = (
                    (3840, 1906)
                    if m == "117092"
                    else (4096, 1084 if m == "132877" else 1080)
                )
                if not (0 < x < width and 0 < y < height):
                    raise ValueError(i)
                values = ["candidate", int(x), int(y), source]
            else:
                if not np.isnan([x, y]).all():
                    raise ValueError(i)
                values = ["unresolved", "", "", ""]
            w.writerow([i, i * 40, first + i * 3600, "1/90000", *values])
    tmp.replace(path)
    return path


if __name__ == "__main__":
    for m in MATCHES:
        tracks, tag = variants(m)
        export(m, tracks["selected"], tag)
        np.savez(ROOT / f"tracks-{m}.npz", **tracks, source=tag)
