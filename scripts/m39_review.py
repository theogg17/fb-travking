"""Counterfactual review of observed M3.8 positions. No annotations enter inference."""

import csv
import itertools
import sys

import numpy as np

from scripts.m35_track import inputs
from scripts.m38_agents import norm
from scripts.m38_track import point
from scripts.m39_appearance import PRIOR, ROOT, profile


def load(m):
    with (PRIOR / f"M38_{m}.csv").open() as f:
        rows = list(csv.DictReader(f))
    _, n, first = profile(m)
    if len(rows) != n or any(
        int(r["frame"]) != t or int(r["pts"]) != first + 3600 * t
        for t, r in enumerate(rows)
    ):
        raise ValueError("Clock")
    b = np.array([point(r) for r in rows])
    np.testing.assert_equal(b, np.load(PRIOR / f"arms-{m}.npz")["selected"])
    air = np.array(
        [
            r["state"] in ("flight_gap", "flight_boundary", "possible_flight")
            for r in rows
        ]
    )
    return rows, b, air


def chunks(y):
    a = np.flatnonzero(np.isfinite(y[:, 0]))
    split = (np.diff(a) > 3) | (norm(np.diff(y[a], axis=0)) > 55 * np.diff(a))
    return [t for t in np.split(a, np.flatnonzero(split) + 1) if len(t)]


def conflicts(y):
    a = np.flatnonzero(np.isfinite(y[:, 0]))
    dt = np.diff(a)
    jump = (dt <= 3) & (norm(np.diff(y[a], axis=0)) > 55 * dt)
    return list(zip(a[:-1][jump], a[1:][jump]))


def pick(pool, x, pr, t, target, radius):
    # Use a reserve peak only when it agrees more closely with the predicted position.
    dist = norm(pool[t] - target)
    rank = dist.copy()
    rank[: x.shape[1]] -= 1.8 * pr[t] + 0.4
    rank[(pool[t, :, 0] <= 0) | (dist > radius)] = np.inf
    j = rank.argmin()
    if not np.isfinite(rank[j]):
        return None
    return pool[t, j], float(pr[t, j]) if j < x.shape[1] else 0.0


def detours(b, air, pool, x, pr):
    # Two jumps with opposite signs enclosing a brief excursion. Both ends
    # must agree with the same smooth path, supported by observed peaks.
    y = b.copy()
    edges = np.flatnonzero(norm(np.diff(b, axis=0)) > 17)
    for i, j in itertools.pairwise(edges):
        if i < 2 or j + 3 >= len(b) or j - i > 12 or air[i - 2 : j + 4].any():
            continue
        segment = b[i - 2 : j + 4]
        if not np.isfinite(segment).all():
            continue
        v = (b[j + 1] - b[i]) / (j + 1 - i)
        if (
            not 1 <= norm(v) <= 12
            or max(norm(v - (b[i] - b[i - 2]) / 2), norm(v - (b[j + 3] - b[j + 1]) / 2))
            > 5
        ):
            continue
        t = np.arange(i + 1, j + 1)
        predicted = b[i] + (t - i)[:, None] * v
        if norm(b[t] - predicted).min() < 13:
            continue
        cand = [pick(pool, x, pr, k, u, 5) for k, u in zip(t, predicted)]
        if any(a is None for a in cand):
            continue
        pts, q = map(np.array, zip(*cand))
        if (
            q.mean() < 0.15
            or norm(np.diff(np.vstack([b[i], pts, b[j + 1]]), n=2, axis=0)).max() > 7
        ):
            continue
        y[t] = pts
    return y


def continue_path(y, air, pool, x, pr, anchor, step, length):
    # At an abrupt discontinuity continue the previous (or later) hypothesis.
    t = anchor + step * np.arange(-4, 1)
    if t.min() < 0 or t.max() >= len(y) or air[t].any() or not np.isfinite(y[t]).all():
        return []
    tail = y[t].copy()
    v = (tail[-1] - tail[0]) / 4
    if not 1.2 <= norm(v) <= 35 or norm(np.diff(tail, axis=0) - v).max() > 4:
        return []
    points = []
    for k in range(1, min(length, 16) + 1):
        j = anchor + k * step
        if not 0 <= j < len(y) or air[j] or not np.isfinite(y[j, 0]):
            break
        target = tail[-1] + v
        cand = pick(pool, x, pr, j, target, 4.5)
        if cand is None or norm(y[j] - target) < 16:
            break
        pt, q = cand
        points.append((j, pt, q))
        tail = np.vstack([tail[1:], pt])
        v = (tail[-1] - tail[0]) / 4
    return points


def revise(b, air, pool, x, pr, small, strict):
    y = detours(b, air, pool, x, pr)
    tags = np.full(len(b), "", dtype="U24")
    tags[norm(y - b) > 0] = "two_sided"
    base = y.copy()
    for a, c in conflicts(base):
        if c - a != 1 or air[a] or air[c]:
            continue
        choices = []
        for anchor, step in [(a, 1), (c, -1)]:
            pts = continue_path(base, air, pool, x, pr, anchor, step, 16)
            if len(pts) < 4:
                continue
            t = np.array([k for k, _, _ in pts])
            prior = np.where(norm(x[t] - base[t, None]) <= 4, pr[t], 0).max(1)
            quality = np.array([q for _, _, q in pts])
            # Smoothness alone is unsafe when both objects are moving.
            strong = (
                (quality > 0).mean() >= 0.65
                and quality.mean() >= 0.10
                and quality.mean() >= prior.mean() - 0.07
            )
            alt = np.array([u for _, u, _ in pts])
            aligned = (norm(small[t, :, :2] - alt[:, None]) <= 4) & (
                small[t, :, 2] > 35
            )
            reserve = (
                aligned.any(1).all()
                and np.median(prior) < 0.22
                and norm(base[t[-1]] - base[t[0]]) < 5
            )
            if not strong and not (strict and reserve):
                continue
            choices.append((len(t) + 4 * (quality.mean() - prior.mean()), pts, step))
        if not choices:
            continue
        choices.sort(key=lambda z: -z[0])
        if len(choices) > 1 and choices[0][0] - choices[1][0] < 3:
            continue
        _, pts, step = choices[0]
        if any(tags[k] for k, _, _ in pts):
            continue
        if strict:
            # Never just move the jump. If the rest is an unsupported slow
            # fragment, withdraw it. Otherwise abstain from editing.
            side = next(t for t in chunks(base) if pts[0][0] in t)
            if air[side].any() or not np.isin([k for k, _, _ in pts], side).all():
                continue
            remaining = np.setdiff1d(side, [k for k, _, _ in pts])
            if len(remaining):
                if (
                    len(side) > 26
                    or norm(base[side[-1]] - base[side[0]]) / (side[-1] - side[0]) > 1
                ):
                    continue
                quality = np.where(
                    norm(x[side] - base[side, None]) <= 4, pr[side], 0
                ).max(1)
                if quality.mean() > 0.22 or (tags[remaining] != "").any():
                    continue
                y[remaining] = np.nan
                tags[remaining] = "weak_fragment"
        for k, pt, _ in pts:
            y[k] = pt
            tags[k] = "forward" if step == 1 else "backward"
    return y, tags


def screen(b, air, features, tags):
    reject = np.zeros(len(b), bool)
    watch = reject.copy()
    broken = {i for pair in conflicts(b) for i in pair}
    for t in chunks(b):
        if len(t) < 10 or air[t[0] : t[-1] + 1].any() or (tags[t] != "").any():
            continue
        speed = norm(b[t[-1]] - b[t[0]]) / (t[-1] - t[0])
        if not 0.5 < speed < 3.6:
            continue
        above, below, core = features[t].mean(0)
        suspicious = core > 0.14 and (
            max(above, below) > 0.61
            or (above + below > 0.75 and (t[0] in broken or t[-1] in broken))
        )
        if not suspicious:
            continue
        watch[t] = True
        velocity = np.diff(b[t], axis=0) / np.diff(t)[:, None]
        jitter = norm(velocity - np.median(velocity, axis=0)).mean()
        # Smooth dribbling in front of a person can look like a boot.
        persistent = np.quantile(features[t, 2], 0.2) > 0.12
        if persistent and (jitter > 0.85 or below > 0.25 or core > 0.4):
            reject[t] = True
    return reject, watch


def run(m):
    _rows, b, air = load(m)
    x, _, _, _, _, pool = inputs(m)
    with np.load(f"runs/m36/pred-{m}.npz") as z:
        np.testing.assert_equal(x, z["x"])
        pr = (z["visual"] + z["sequence"]) / 2
    small = np.load(PRIOR / f"small-{m}.npy")
    raw, _ = revise(b, air, pool, x, pr, small, False)
    y, tags = revise(b, air, pool, x, pr, small, True)
    trajectory = y.copy()
    watch = np.zeros(len(b), bool)
    if m != "117092":
        with np.load(ROOT / f"body-{m}.npz") as z:
            np.testing.assert_equal(z["xy"], b)
            reject, watch = screen(b, air, z["features"], tags)
        y[reject] = np.nan
        tags[reject] = "body"
    if set(conflicts(y)) - set(conflicts(b)):
        raise ValueError("Displaced jump")
    np.testing.assert_equal(y[air], b[air])
    ROOT.mkdir(exist_ok=True, parents=True)
    np.savez(
        ROOT / f"review-{m}.npz",
        base=b,
        raw=raw,
        trajectory=trajectory,
        selected=y,
        tags=tags,
        watch=watch,
    )
    print(
        m,
        len(conflicts(b)),
        len(conflicts(y)),
        np.unique(tags, return_counts=True),
        flush=True,
    )


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
