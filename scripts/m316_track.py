"""Offline camera coordinates. Never replace baseline observations."""

import itertools

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from scripts.m314_score import rows, write
from scripts.m316_extract import DEV, OUT, N
from scripts.m316_sky import airborne


def near(xy, actors):
    delta = xy[:, None, :] - actors[:, :, :2]
    h = np.maximum(actors[:, :, 2], 1)
    d = np.linalg.norm(delta, axis=2) / h
    torso = (
        (abs(delta[:, :, 0]) < 0.19 * h)
        & (delta[:, :, 1] < -0.32 * h)
        & (delta[:, :, 1] > -1.08 * h)
    )
    return np.nan_to_num(d, nan=100).min(1), torso.any(1)


def tracklets(f, actors):
    n = len(f)
    valid = (
        (f[:, :, 2] >= 4)
        & (f[:, :, 2] <= 16)
        & (f[:, :, 3] > 0.51)
        & (f[:, :, 5] > 40)
        & (f[:, :, 6] > -14)
    )
    pt = np.where(valid[:, :, None], f[:, :, :2], -1e4)
    trees = [cKDTree(x) for x in pt]
    tau = np.arange(-4, 5)[:, None]
    for t in range(4, n - 4):
        d = cdist(pt[t - 4], pt[t + 4])
        i, j = np.where((d < 355) & valid[t - 4, :, None] & valid[t + 4, None, :])
        if not len(i):
            continue
        v = (pt[t + 4, j] - pt[t - 4, i]) / 8
        mid = (pt[t + 4, j] + pt[t - 4, i]) / 2
        e, k = trees[t].query(mid)
        keep = np.flatnonzero(e <= np.where(d[i, j] > 20, 12, 2.4))
        if not len(keep):
            continue
        c = pt[t, k[keep]]
        pred = (
            c + v[keep] * tau[:, :, None] + (mid[keep] - c) * (tau[:, :, None] / 4) ** 2
        )
        err, idx = map(
            np.stack, zip(*(trees[t + a - 4].query(q) for a, q in enumerate(pred)))
        )
        for u in np.flatnonzero((err <= 2.25).sum(0) >= 7):
            times = np.flatnonzero(err[:, u] <= 2.25) + t - 4
            ix = idx[times - t + 4, u]
            points = f[times, ix]
            xy = points[:, :2]
            r = points[:, 2]
            if np.ptp(r) > max(4, np.median(r) * 0.65):
                continue
            speed = np.linalg.norm(v[keep[u]])
            a = np.polyfit(times - t, xy, 2)
            residual = np.linalg.norm(
                np.c_[(times - t) ** 2, times - t, np.ones(len(times))] @ a - xy, axis=1
            )
            if residual.mean() > 1 or np.linalg.norm(a[0]) > 0.88:
                continue
            foot, torso = near(xy, actors[times])
            q, edge, aspect = np.median(points[:, [7, 6, 3]], axis=0)
            sat, green, kit, std = np.median(points[:, 9:13], axis=0)
            clean = green >= 0.875 and kit <= 0.063 and std < 26 and sat < 31
            if speed >= 1.6:
                if not clean and not (
                    speed >= 6
                    and sat < 23
                    and q > 165
                    and edge > 30
                    and residual.mean() < 0.8
                ):
                    continue
                if (
                    q < (108 if clean else 128)
                    or edge < (9 if clean else 18)
                    or aspect < 0.65
                    or torso.mean() > 0.45
                    or np.median(points[:, 8]) < 36
                ):
                    continue
                mode = (
                    "arc"
                    if speed >= 3.5 and a[0, 1] > 0.09 and abs(a[0, 0]) < 0.26
                    else "motion"
                )
            else:
                if not clean or np.linalg.norm(np.ptp(xy, axis=0)) < 0.85:
                    continue
                if (
                    q < 145
                    or edge < 27
                    or aspect < 0.70
                    or torso.mean() > 0.2
                    or np.median(r) < 5
                ):
                    continue
                mode = "slow"
            yield times, ix, mode, float(np.median(foot))


def propose(f, links, context=True):
    votes = {}
    for ts, ix, mode, foot in links:
        if mode == "slow" and (len(ts) < 8 or (context and foot > 1.55)):
            continue
        for t, j in zip(ts, ix):
            key = (t, j, mode)
            votes[key] = votes.get(key, 0) + 1
    best = [[] for _ in f]
    for (t, j, mode), v in votes.items():
        if v < 2 and mode != "arc":
            continue
        x, y = f[t, j, :2]
        q = f[t, j, 7]
        if (
            mode == "slow"
            and (np.linalg.norm(f[::10, :, :2] - [x, y], axis=2) < 6).any(1).sum() > 15
        ):
            continue
        best[t].append(
            (v + q / 100 + (mode != "slow") * 5 + (mode == "arc") * 3, j, mode)
        )
    out = []
    for t, opts in enumerate(best):
        if not opts:
            out.append(None)
            continue
        opts.sort(reverse=True)
        s, j, mode = opts[0]
        if any(s - z < 2 and k != j for z, k, _ in opts[1:]):
            out.append(None)
            continue
        out.append((f[t, j, :2], mode))
    return cleanup(out)


def cleanup(out):
    ids = np.array([i for i, p in enumerate(out) if p is not None], dtype=int)
    if not len(ids):
        return out
    xy = np.array([out[i][0] for i in ids])
    dt = np.diff(ids)
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / dt
    for part in np.split(ids, np.flatnonzero((dt > 4) | (speed > 45)) + 1):
        slow = sum(out[i][1] == "slow" for i in part) > 0.6 * len(part)
        z = np.array([out[i][0] for i in part])
        span = np.linalg.norm(np.ptp(z, axis=0))
        if len(part) < (17 if slow else 9) or span < (6 if slow else 25):
            for i in part:
                out[i] = None
    return out


def base(m, t):
    if t in DEV:
        clip = m + ("-90" if t == 2250 else "")
        a = [r for r in rows("runs/m315/observations.csv") if r["clip"] == clip]
    else:
        a = rows(OUT / f"base-{m}-{t}.csv")
    if len(a) != N or any(int(r["source_frame"]) != i + t for i, r in enumerate(a)):
        raise ValueError("alignment")
    return a


def merge(b, proposals):
    if len(b) != len(proposals):
        raise ValueError("length")
    out = []
    for i, (r, p) in enumerate(zip(b, proposals)):
        xy = None
        mode = "unresolved"
        if r["x_px"] != "":
            xy = np.array([float(r["x_px"]), float(r["y_px"])])
            mode = "baseline"
        elif p is not None:
            pt, kind = p
            if all(
                np.linalg.norm(pt - [float(b[j]["x_px"]), float(b[j]["y_px"])])
                <= 45 * abs(j - i) + 12
                for j in range(max(0, i - 6), min(len(b), i + 7))
                if b[j]["x_px"] != ""
            ):
                xy, mode = pt, kind
        out.append(
            {
                "frame": i,
                "source_frame": r["source_frame"],
                "ms": 40 * i,
                "state": "observed" if xy is not None else "unresolved",
                "origin": mode,
                "x_px": xy[0] if xy is not None else "",
                "y_px": xy[1] if xy is not None else "",
            }
        )
    return out


def bridge(out):
    result = [dict(r) for r in out]
    ids = [i for i, r in enumerate(out) if r["state"] == "observed"]

    def pos(i):
        return np.array([float(out[i][k]) for k in ["x_px", "y_px"]])

    for a, b in itertools.pairwise(ids):
        if not (1 < b - a <= 4 and a >= 2 and b + 2 < len(out)):
            continue
        if not all(out[i]["state"] == "observed" for i in [a - 2, a - 1, b + 1, b + 2]):
            continue
        v = (pos(b) - pos(a)) / (b - a)
        if np.linalg.norm(v) > 40:
            continue
        if (
            max(
                np.linalg.norm(v - (pos(a) - pos(a - 2)) / 2),
                np.linalg.norm(v - (pos(b + 2) - pos(b)) / 2),
            )
            > 3
        ):
            continue
        for i in range(a + 1, b):
            x, y = pos(a) + v * (i - a)
            result[i].update(state="estimated", origin="bridge", x_px=x, y_px=y)
    return result


def stopped(proposals, f, actors):
    out = proposals.copy()
    for i, item in enumerate(proposals):
        if item is None or item[1] not in ("slow", "motion"):
            continue
        pt = item[0]
        for direction in (1, -1):
            neighbor = i + direction
            if not 0 <= neighbor < len(f) or proposals[neighbor] is not None:
                continue
            segment = []
            for step in range(1, 26):
                t = i + direction * step
                if not 0 <= t < len(f) or proposals[t] is not None:
                    break
                d = np.linalg.norm(f[t, :, :2] - pt, axis=1)
                j = d.argmin()
                row = f[t, j]
                if d[j] > 4 or not (
                    5 <= row[2] <= 14
                    and row[7] >= 142
                    and row[10] >= 0.88
                    and row[11] < 0.09
                ):
                    break
                segment.append((t, row[:2]))
            if len(segment) < 7:
                continue
            ts, points = zip(*segment)
            foot, torso = near(np.array(points), actors[list(ts)])
            if torso.any() or np.median(foot) > 1.6:
                continue
            if (np.linalg.norm(f[::10, :, :2] - pt, axis=2) < 5).any(1).sum() > 14:
                continue
            for t, xy in segment:
                out[t] = (xy, "stop")
    return out


def assemble(f, a, b, sky):
    links = list(tracklets(f, a))
    flight = cleanup(airborne(sky))
    result = {}
    for name, use_feet in [("track", True), ("loose", False)]:
        cand = stopped(propose(f, links, use_feet), f, a)
        for i, arc in enumerate(flight):
            if arc is not None and cand[i] is None:
                cand[i] = arc
        result[name] = bridge(merge(b, cand))
    return result


def process(m, t):
    with np.load(OUT / f"{m}-{t}.npz") as z:
        result = assemble(z["f"], z["actors"], base(m, t), z["sky"])
    for name, data in result.items():
        write(OUT / f"{name}-{m}-{t}.csv", data)
    print(m, t, flush=True)


if __name__ == "__main__":
    import sys

    process(sys.argv[1], int(sys.argv[2]))
