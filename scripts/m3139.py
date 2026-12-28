"""Offline hypotheses for slow play. Never overwrite a baseline observation."""

import json
from pathlib import Path

import numpy as np

from scripts.m310_report import write
from scripts.m312_score import point, rows
from scripts.m3139_extract import DEST, scale


def field(x, y):
    # Approximate coordinates in pitch fractions. Linear interpolation along touchlines.
    left = np.interp(y, [485, 534, 557, 650, 900], [2935, 2580, 2420, 1770, 100])
    right = np.interp(y, [505, 554, 582, 670, 900], [4121, 4430, 4565, 5040, 6200])
    u = (x - left) / (right - left)
    top = 485 + 20 * u
    v = (y - top) / (900 - top)
    return np.array([u, 4.3 * v / (1 + 3.3 * v)])


def zone(x, y):
    u, v = field(x, y)
    return min(u, 1 - u) < 0.08 and min(v, 1 - v) < 0.10


def context(p, players):
    x, y = p
    if not len(players):
        return "unknown"
    q = np.asarray(players)
    q = q[(q[:, 1] >= 480) & (q[:, 1] <= 900)]
    a = np.array([field(*r) for r in q]).reshape(-1, 2)
    a = a[((a >= -0.04) & (a <= 1.04)).all(axis=1)]
    if len(a) < 7:
        return "unknown"
    u, v = field(x, y)
    if u > 0.5:
        a[:, 0] = 1 - a[:, 0]
        u = 1 - u
    box = (a[:, 0] < 0.21) & (abs(a[:, 1] - 0.5) < 0.33)
    dist = np.linalg.norm((a - [u, v]) * [105, 68], axis=1)
    near = dist.min()
    if -0.1 <= u < 0.08 and min(v, 1 - v) < 0.1 and box.sum() >= 6:
        return "corner"
    if (
        -0.06 <= u <= 0.10
        and abs(v - 0.5) < 0.20
        and box.sum() <= 4
        and near < 10
        and sum(a[:, 0] > 0.25) >= 5
    ):
        return "goal_kick"
    if 0.1 < u < 0.43 and 0.06 < v < 0.94 and near < 6:
        direction = np.array([-u * 105, (0.5 - v) * 68])
        direction /= np.linalg.norm(direction)
        offsets = (a - [u, v]) * [105, 68]
        depth = offsets @ direction
        lateral = offsets @ np.array([-direction[1], direction[0]])
        wall = (depth >= 6) & (depth <= 14) & (abs(lateral) < 5)
        if wall.sum() >= 2 and np.ptp(depth[wall]) <= 5:
            return "free_kick"
    return "nearby" if near < 7 else "open"


def candidates(data):
    # Require repeated appearance in a symmetric window, allowing slow drift.
    for i, (players, peaks) in enumerate(data):
        options = []
        for x, y, peak, n, body, above, white in peaks:
            u, v = field(x, y)
            if (
                not (-0.10 < u < 1.10 and -0.085 < v < 1.04)
                or body > 0.10
                or above > 0.23
                or white < 116
            ):
                continue
            s = scale(y)
            matches = []
            for j in range(max(0, i - 6), min(len(data), i + 7)):
                if j == i:
                    continue
                ok = [
                    r
                    for r in data[j][1]
                    if r[4] < 0.13
                    and r[5] < 0.28
                    and (r[0] - x) ** 2 + (r[1] - y) ** 2
                    < ((2 + 2.7 * abs(i - j)) * s) ** 2
                ]
                if ok:
                    matches.append(j)
            if len(matches) < 4 or not min(matches) < i < max(matches):
                continue
            label = context((x, y), players)
            score = len(matches) + min(peak / 10, 4) - 12 * (body + above)

            # Measure approach to the candidate using the closest foreground feet.
            def nearest(j, x=x, y=y, s=s):
                return min(
                    [np.hypot(px - x, py - y) / s for px, py in data[j][0]] + [100]
                )

            approach = nearest(max(0, i - 5)) - nearest(i)
            options.append((score, label, x, y, peak, len(matches), float(approach)))
        yield options


def choose(options, mode):
    bonus = {
        "corner": 5,
        "free_kick": 3,
        "goal_kick": 3,
        "nearby": 1,
        "open": -1,
        "unknown": 0,
    }
    ranked = []
    for item in options:
        score, label, x, y, *_ = item
        if mode == "vision":
            b = 0
        elif mode == "geometry":
            b = 5 if zone(x, y) else 0
        elif mode == "motion":
            b = bonus[label] + np.clip(item[-1] / 15, -1, 1)
        elif mode == "proximity":
            b = 1 if label in ("nearby", "free_kick", "goal_kick") else 0
        else:
            b = bonus[label]
        ranked.append((score + b, item))
    ranked.sort(reverse=True)
    if not ranked or ranked[0][0] < 12:
        return None
    if any(
        ranked[0][0] - s < 1.5
        and np.linalg.norm(np.subtract(item[2:4], ranked[0][1][2:4])) > 9
        for s, item in ranked[1:]
    ):
        return None
    return ranked[0][1]


def linked(points, k, xy, s):
    for sign in [-1, 1]:
        idx = [
            j
            for j in range(k + sign, k + 26 * sign, sign)
            if 0 <= j < len(points) and np.isfinite(points[j]).all()
        ]
        if len(idx) < 3:
            continue
        first, last = idx[0], idx[2]
        velocity = (points[last] - points[first]) / abs(last - first)
        # Backtrack to any plausible touch between the sampled rest and the anchor.
        times = np.arange(abs(first - k) + 1)
        residual = points[first] - xy - times[:, None] * velocity
        if (
            np.linalg.norm(points[first] - xy) < 50 * s
            and np.linalg.norm(residual, axis=1).min() < 9 * s
        ):
            return True
    return False


def guard(marks, points, mode):
    accepted = {}
    for t, r in marks.items():
        _, _label, x, y, *_ = r
        s = scale(y)
        neighbors = [
            k
            for k in range(t - 50, t + 51, 5)
            if k in marks
            and np.linalg.norm(np.subtract(marks[k][2:4], [x, y]))
            <= (4 + abs(t - k) * 0.7) * s
        ]
        if len(neighbors) < 6:
            continue
        clustered = sum(marks[k][1] == "corner" for k in neighbors) >= 5
        if zone(x, y) and (mode in ("vision", "geometry", "proximity") or clustered):
            accepted[t] = r
            continue
        # Require connection to a separate observed track for other situations.
        for k in neighbors:
            if linked(points, k, marks[k][2:4], s):
                accepted[t] = r
                break
    return accepted


def predict(data, base, mode):
    out = [dict(r, restart="none") for r in base]
    if len(data) != (len(base) + 4) // 5 or any(
        int(r["frame"]) != i for i, r in enumerate(base)
    ):
        raise ValueError("clock")
    points = np.array([point(r) for r in base])
    marks = {}
    for i, options in enumerate(data):
        t = i * 5
        if np.isfinite(points[t]).any():
            continue
        pick = choose(options, mode.removesuffix("_raw"))
        if not pick:
            continue
        score, label, x, y, *_ = pick
        around = points[max(0, t - 12) : t + 13]
        if np.any(np.linalg.norm(around - [x, y], axis=1) > 60 * scale(y)):
            continue
        marks[t] = pick
    if not mode.endswith("_raw"):
        marks = guard(marks, points, mode)
    for t, (score, label, x, y, *_) in marks.items():
        out[t].update(
            x_px=x,
            y_px=y,
            source="restart",
            score="",
            state="visual",
            projection="blocked",
            restart=label,
        )
        for gap in (5, 10, 15):
            if t - gap not in marks:
                continue
            prev = marks[t - gap]
            if (
                np.linalg.norm(np.subtract(prev[2:4], [x, y]))
                <= 3 + gap * 0.65 * scale(y)
                and not np.isfinite(points[t - gap : t]).any()
            ):
                for j in range(t - gap + 1, t):
                    u, v = np.round(
                        np.add(
                            [x, y], np.subtract(prev[2:4], [x, y]) * ((t - j) / gap)
                        ),
                        2,
                    )
                    out[j].update(
                        x_px=u,
                        y_px=v,
                        source="restart_bridge",
                        score="",
                        state="estimated",
                        projection="blocked",
                        restart=label if label == prev[1] else "uncertain",
                    )
            break
    return out


MODES = [
    "vision_raw",
    "proximity_raw",
    "context_raw",
    "vision",
    "geometry",
    "proximity",
    "context",
    "motion",
]


def run(path, baseline):
    data = json.loads(path.read_text())
    opts = list(candidates(data))
    base = rows(baseline)
    for mode in MODES:
        write(DEST / f"{mode}-{path.stem}.csv", predict(opts, base, mode))


if __name__ == "__main__":
    for path in sorted(DEST.glob("F*.json")):
        run(path, Path("runs/m3138") / f"M3138_{path.stem}.csv")
