"""Offline image-space fusion. No inferred point is fed back to the detector."""

import csv
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d

from scripts.m35_track import fill, local
from scripts.m36_track import data, start
from scripts.m37_flight import arcs
from scripts.m37_sky import ROOT, profile, read


def cues(x, people):
    """Soft directional vote and weak collective advance, in camera pixels."""
    result = []
    for k in range(0, len(x), 200):
        p = people[k : k + 200, None, :, :]
        d = x[k : k + 200, :, None, :] - p[..., :2]
        v = p[..., 3:]
        r = np.linalg.norm(d, axis=-1)
        h = p[..., 2]
        valid = np.isfinite(p).all(-1)
        count = valid.sum(-1)
        dot = (
            np.sum(d * v, -1)
            / np.maximum(1, r)
            / np.maximum(2, np.linalg.norm(v, axis=-1))
        )
        w = np.exp(-r / (4 * h))
        vote = np.nansum(dot * w, -1) / np.maximum(1, np.nansum(w, -1))
        center = np.nansum(p[..., :2], 2) / np.maximum(count[..., None], 1)
        drift = np.nansum(v, 2) / np.maximum(count[..., None], 1)
        rel = x[k : k + 200] - center
        block = (
            np.linalg.norm(rel, axis=-1) - np.linalg.norm(rel - 16 * drift, axis=-1)
        ) / 60
        feet = np.any((r < 0.23 * h), axis=-1)
        result.append(
            np.where(
                count >= 10,
                0.08 * vote + 0.012 * np.clip(block, -1, 1) - 0.035 * feet,
                0,
            )
        )
    return np.concatenate(result)


def coherent(z):
    out = np.full_like(z, np.nan)
    a = np.flatnonzero(np.isfinite(z[:, 0]))
    for t in np.split(a, np.flatnonzero(np.diff(a) > 3) + 1):
        if len(t) < 5:
            continue
        v = np.diff(z[t], axis=0) / np.diff(t)[:, None]
        # Reject the unstable lead-in to a discontinuity. Keep a clean restart.
        typical = np.median(v, axis=0)
        jumps = np.flatnonzero(np.linalg.norm(v - typical, axis=1) > 13)
        safe = np.ones(len(t), bool)
        for j in jumps:
            safe[max(0, j - 6) : j + 1] = False
        kept = t[safe]
        for block in np.split(kept, np.flatnonzero(np.diff(kept) > 3) + 1):
            if len(block) >= 5:
                out[block] = z[block]
    return out


def flights(obs):
    track = np.full((len(obs), 2), np.nan)
    curve = track.copy()
    for t, u, outside, c in arcs(obs):
        if (
            len(t) < 12
            or not 0.035 <= c[2, 1] <= 0.65
            or np.ptp(u[:, 1]) < 25
            or (outside < 3 and np.ptp(u[:, 1]) < 60)
            or np.linalg.norm(c[1]) < 4
        ):
            continue
        if np.isfinite(curve[t[0] : t[-1] + 1]).any():
            continue
        h = np.arange(t[0], t[-1] + 1) - t.mean()
        curve[t[0] : t[-1] + 1] = np.c_[np.ones(len(h)), h, h * h] @ c
        track[t] = u
    return track, curve


def classify(y, air, people):
    n = len(y)
    known = np.isfinite(y[:, 0])
    state = np.where(known, "free_or_unknown", "unresolved").astype("U32")
    distance = np.linalg.norm(y[:, None] - people[:, :, :2], axis=2) / people[:, :, 2]
    idx = np.nan_to_num(distance, nan=np.inf).argmin(1)
    t = np.arange(n)
    near = distance[t, idx] < 0.53
    before = np.full_like(y, np.nan)
    after = before.copy()
    before[3:] = (y[3:] - y[:-3]) / 3
    after[:-3] = before[3:]
    speed = np.linalg.norm(before - people[t, idx, 3:], axis=1)
    continuous = (
        uniform_filter1d((near & (speed < 3)).astype(float), 7, mode="constant") > 0.55
    )
    state[continuous & near] = "possible_carry"
    change = np.linalg.norm(after - before, axis=1)
    touch = (
        near
        & (change > 6)
        & (
            np.maximum(np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1))
            < 40
        )
    )
    state[touch] = "possible_contact"
    state[air] = "possible_flight"
    est = np.full_like(y, np.nan)
    for a, b in zip(np.flatnonzero(known)[:-1], np.flatnonzero(known)[1:]):
        if not 1 < b - a <= 6 or air[a] != air[b]:
            continue
        v = (y[b] - y[a]) / (b - a)
        if not np.isfinite([before[a], after[b]]).all() or np.linalg.norm(v) > 42:
            continue
        if max(np.linalg.norm(v - before[a]), np.linalg.norm(v - after[b])) > 5:
            continue
        j = np.arange(a + 1, b)
        est[j] = y[a] + (j - a)[:, None] * v
        state[j] = "flight_gap" if air[a] else "short_gap"
    return state, est


def run(m):
    b, pool, x, v, s, c, f = data(m)
    old = np.load(f"runs/m36/tracks-{m}.npz")
    if not np.array_equal(old["m35"], b, equal_nan=True):
        raise ValueError("Base mismatch")
    people = np.load(ROOT / f"people-{m}.npy")
    net = np.load(ROOT / f"net-{m}.npy")
    if people.shape != (len(b), 32, 5) or net.shape != v.shape:
        raise ValueError("Invalid cache")
    prob = (s + v) / 2
    tracks = {"m35": b, "m36": old["selected"]}
    prior = cues(x, people)
    mixed = 0.65 * prob + 0.35 * net
    for key, p in [
        ("guard", prob),
        ("neural", mixed),
        ("motion", prob + prior),
        ("fusion", mixed + prior),
    ]:
        if m == "117092":
            tracks[key] = (
                np.load("runs/context/ablation.npz")["runs"]
                if key in ("motion", "fusion")
                else b
            )
        else:
            z = start(x, p.clip(0, 1), c, f)
            tracks[key] = fill(b, coherent(local(z, pool)))
    sky, curve = flights(read(m))
    np.savez(ROOT / f"arms-{m}.npz", **tracks, sky=sky, curve=curve)
    print(m, flush=True)


def export(m, key):
    z = np.load(ROOT / f"arms-{m}.npz")
    sky = z["sky"]
    base = z[key]
    curve = z["curve"]
    air = np.isfinite(curve[:, 0])
    y = base.copy()
    y[air] = sky[air]
    compatible = (
        air & ~np.isfinite(sky[:, 0]) & (np.linalg.norm(base - curve, axis=1) <= 5)
    )
    y[compatible] = base[compatible]
    seen = np.isfinite(y[:, 0])
    source = np.select(
        [air & seen & ~compatible, np.all(y == z["m35"], axis=1), seen],
        ["upper", "m35", key],
        default="",
    )
    state, est = classify(y, air & seen, np.load(ROOT / f"people-{m}.npy"))
    gap = air & ~seen
    est[gap] = curve[gap]
    state[gap] = "flight_gap"
    _, n, first = profile(m)
    if len(y) != n:
        raise ValueError("Invalid length")
    with (ROOT / f"M37_{m}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "frame",
                "ms",
                "pts",
                "time_base",
                "state",
                "x_px",
                "y_px",
                "source",
                "estimated_x_px",
                "estimated_y_px",
                "projection",
            ]
        )
        for t in range(n):
            w.writerow(
                [
                    t,
                    t * 40,
                    first + t * 3600,
                    "1/90000",
                    state[t],
                    *(map(int, y[t]) if source[t] else ["", ""]),
                    source[t],
                    *(np.round(est[t], 2) if np.isfinite(est[t, 0]) else ["", ""]),
                    "blocked" if air[t] or not source[t] else "unverified",
                ]
            )
    return y, state, est


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
