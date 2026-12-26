"""Offline sparse motion model. No reference positions or match-time priors."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from scripts.m3_track import export, load_inputs, rank


def shortlist(a, b, s, k=28):
    # Color-only peaks may be absent from the 100 luma proposals.
    # Suppress those lacking support from the luma detector in nearby frames.
    extra = np.full(b.shape[:2], -999.0, dtype=np.float32)
    for t, bx in enumerate(b):
        d = cdist(bx[:, :2], a[t, :, :2]).min(1)
        near = a[max(t - 2, 0) : t + 3, :, :2].reshape(-1, 2)
        mask = (d > 3) & (bx[:, 2] > 38) & (bx[:, 7] > 8) & (bx[:, 0] > 0)
        j = np.flatnonzero(mask)
        ok = cdist(bx[j, :2], near).min(1) < 25
        extra[t, j[ok]] = np.clip(0.65 * bx[j[ok], 2] - 14, 0, 40)
    xy = np.concatenate([a[:, :, :2], b[:, :, :2]], 1)
    strength = np.concatenate([s, extra], 1)
    order = np.argsort(-strength, axis=1)[:, :k]
    n = np.arange(len(a))[:, None]
    return xy[n, order], strength[n, order]


def support(xy, s, radius):
    # Score approximately constant-velocity triplets centered on each hypothesis.
    n, k = s.shape
    total = np.zeros_like(s)
    for lag in range(1, radius + 1):
        for start in range(lag, n - lag, 64):
            t = np.arange(start, min(start + 64, n - lag))
            if not len(t):
                continue
            delta = xy[t - lag, :, None, :] - xy[t, None, :, :]
            d2 = (delta**2).sum(-1)
            # Retain up to four nearby predecessors per center.
            idx = np.argsort(d2, axis=1)[:, :4, :]
            offsets = delta[np.arange(len(t))[:, None, None], idx, np.arange(k)]
            left = s[(t - lag)[:, None, None], idx]
            pred = xy[t, None, :, :] - offsets
            residual = pred[:, :, :, None, :] - xy[t + lag, None, None, :, :]
            error = np.sqrt((residual**2).sum(-1))
            speed = np.sqrt((offsets**2).sum(-1)) / lag
            q = np.minimum(left[:, :, :, None], s[t + lag, None, None, :])
            value = np.exp(-0.5 * (error / (2.4 + 0.65 * lag)) ** 2) * np.clip(
                (q + 8) / 58, 0, 1
            )
            motion = np.clip(speed / 2, 0, 1) * np.clip((40 - speed) / 10, 0, 1)
            total[t] += (value * (0.15 + 0.85 * motion[:, :, :, None])).max((1, 3))
    return total / radius


def decode(xy, s):
    # Bellman recursion with an explicit blank state and an independent restart.
    n, k = s.shape
    best = np.zeros((n, k))
    prev = np.full((n, k), -1, int)
    end = np.full(n + 1, -1, int)
    done = np.zeros(n + 1)
    for i in range(n):
        best[i] = done[i] - 6.0
        for dt in range(1, min(i, 4) + 1):
            j = i - dt
            dist = cdist(xy[j], xy[i]) / dt
            cost = np.where(
                dist <= 38, best[j, :, None] - 0.021 * dist - 0.63 * (dt - 1), -np.inf
            )
            idx = cost.argmax(0)
            val = cost[idx, np.arange(k)]
            ok = val > best[i]
            best[i, ok] = val[ok]
            prev[i, ok] = j * k + idx[ok]
        best[i] += np.clip((s[i] - 40) / 20, -4, 4)
        p = best[i].argmax()
        if best[i, p] > done[i]:
            done[i + 1] = best[i, p]
            end[i + 1] = i * k + p
        else:
            done[i + 1] = done[i]
            end[i + 1] = end[i]
    result = np.full(n, -1, int)
    cur = end[-1]
    while cur >= 0:
        i, j = divmod(cur, k)
        result[i] = j
        cur = prev[i, j] if prev[i, j] >= 0 else end[i]
    return result


def chunks(xy, idx):
    active = np.flatnonzero(idx >= 0)
    if not len(active):
        return []
    delta = np.linalg.norm(np.diff(xy[active, idx[active]], axis=0), axis=1)
    dt = np.diff(active)
    return np.split(active, np.flatnonzero((dt > 4) | (delta > 32 * dt)) + 1)


def refine(xy, q, idx):
    # Keep segments with sustained displacement and at least one convincing observation.
    result = np.full_like(idx, -1)
    for group in chunks(xy, idx):
        if len(group) < 5:
            continue
        pts = xy[group, idx[group]]
        strength = q[group, idx[group]]
        span = np.linalg.norm(np.ptp(pts, axis=0))
        dist = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
        if span < 10 or span < 0.32 * dist or np.percentile(strength, 85) < 70:
            continue
        result[group] = idx[group]
    # Recover only from real proposals using two nearby observations, in both directions.
    anchors = result.copy()
    for sign in (1, -1):
        for t in range(len(xy)) if sign == 1 else reversed(range(len(xy))):
            if result[t] >= 0:
                continue
            ts = [
                t - d * sign
                for d in range(1, 6)
                if 0 <= t - d * sign < len(xy) and anchors[t - d * sign] >= 0
            ]
            if len(ts) < 2 or abs(ts[0] - t) > 3:
                continue
            i, j = ts[0], ts[-1]
            first, last = xy[i, result[i]], xy[j, result[j]]
            speed = (first - last) / (i - j)
            if (
                np.linalg.norm(speed) > 30
                or np.linalg.norm(
                    xy[ts, anchors[ts]] - first - (np.array(ts) - i)[:, None] * speed,
                    axis=1,
                ).max()
                > 5
            ):
                continue
            expected = first + speed * (t - i)
            err = np.linalg.norm(xy[t] - expected, axis=1)
            ok = (err < 5) & (q[t] > 15)
            if ok.any():
                result[t] = np.argmax(np.where(ok, q[t] - 7 * err, -np.inf))
    return result


def run(root, tracks, out):
    out.mkdir(exist_ok=True, parents=True)
    a, b, people = load_inputs(root, tracks)
    xy, s = shortlist(a, b, rank(a, b, people))
    for name, radius in [("motion", 0), ("three", 1), ("five", 2)]:
        q = s if not radius else s + 42 * support(xy, s, radius) - 9
        export(out / (name + ".csv"), xy, q, decode(xy, q))
    for penalty in (0, 6, 12, 18):
        strength = q - penalty
        idx = refine(xy, strength, decode(xy, strength))
        export(out / f"refined{penalty}.csv", xy, strength, idx)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "tracks", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
