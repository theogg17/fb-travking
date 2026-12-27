"""Joint offline selection with protected airborne segments and explicit abstention."""

import csv
import sys
from itertools import pairwise

import numpy as np

from scripts.m37_sky import ROOT as OLD
from scripts.m37_sky import profile
from scripts.m37_view import point
from scripts.m38_agents import bridge, infer, norm, turns
from scripts.m38_small import ROOT


def load(m):
    with (OLD / f"M37_{m}.csv").open() as f:
        rows = list(csv.DictReader(f))
    _, n, first = profile(m)
    if len(rows) != n or any(
        int(r["frame"]) != i or int(r["pts"]) != first + 3600 * i
        for i, r in enumerate(rows)
    ):
        raise ValueError("Clock mismatch")
    base = np.array([point(r) for r in rows])
    protected = np.array(
        [r["state"] in ("possible_flight", "flight_gap") for r in rows]
    )
    return rows, base, protected


def paths(m, extra):
    a = np.load(ROOT / f"paths-{m}-{int(extra)}.npy")
    if len(a):
        for w in np.split(a, np.flatnonzero(np.diff(a[:, 0])) + 1):
            yield w[:, 1].astype(int), w[:, 2:4], w[:, 5].astype(bool)


def track(m, b, air, p, extra, context, strict=True):
    with np.load(f"runs/m36/pred-{m}.npz") as z:
        x = z["x"]
        pr = (z["sequence"] + z["visual"]) / 2
    y = b.copy()
    src = np.full(len(b), "", dtype="U16")
    options = []
    for t, u, small in paths(m, extra):
        inside = np.isfinite(b[t, 0])
        if inside.all() or air[t[0] : t[-1] + 1].any():
            continue
        match = norm(u - b[t]) <= 6
        if (inside & ~match).any():
            continue
        v = np.diff(u, axis=0) / np.diff(t)[:, None]
        speed = norm(u[-1] - u[0]) / (t[-1] - t[0])
        # Preserve smooth fast passes even if they move >13 px/frame.
        if np.quantile(norm(np.diff(v, axis=0)), 0.9) > 4.5:
            continue
        q = np.where(norm(x[t] - u[:, None]) <= 4, pr[t], 0).max(1)
        support = (q > (0.38 if m == "117092" else 0.08)).mean()
        anchored = match.sum() >= 3
        fast = speed >= 7 and len(t) >= 12
        if not anchored and (support < 0.09 or (m == "117092" and support < 0.4)):
            continue
        gain = 0.0
        if context:
            gain, _, _ = infer(t, u, p[t])
        if strict and m == "117092" and (not anchored or gain < 0.2):
            continue
        utility = support + 0.2 * fast + 0.4 * anchored + 0.34 * gain
        if utility >= 0.43 and (anchored or speed >= 2):
            options.append((utility, t, u, small))
    for _, t, u, small in sorted(options, key=lambda w: -w[0]):
        if (norm(y[t] - u) > 6).any():
            continue
        take = ~np.isfinite(y[t, 0])
        y[t[take]] = u[take]
        src[t[take]] = np.where(small[take], "small", "visual")
    return y, src


def extend(y, src, air, obs):
    # Request fresh peak evidence in a narrow corridor, forward and backward.
    known = np.isfinite(y[:, 0])
    for k in (1, -1):
        for i in np.flatnonzero(known):
            if not 0 <= i - 4 * k < len(y) or not 0 <= i + k < len(y) or known[i + k]:
                continue
            t = i - k * np.arange(4, -1, -1)
            if not known[t].all() or air[t].any():
                continue
            u = y[t]
            v = (u[-1] - u[0]) / 4
            if not 1.5 < norm(v) < 38 or max(norm(np.diff(u, axis=0) - v)) > 3:
                continue
            for j in range(1, 11):
                a = i + k * j
                if not 0 <= a < len(y) or air[a] or np.isfinite(y[a, 0]):
                    break
                pts = obs[a, :, :2]
                q = obs[a, :, 2]
                err = norm(pts - u[-1] - v)
                good = np.flatnonzero((err < 4.5) & (q > 20))
                if not len(good):
                    break
                h = good[np.argmin(err[good] - 0.01 * q[good])]
                u = np.vstack([u[1:], pts[h]])
                v = (u[-1] - u[0]) / 4
                y[a] = pts[h]
                src[a] = "reacquired"


def screen(b, y, src, p, night):
    """Conservative check on new runs only. Avoid following an entire silhouette."""
    new = np.flatnonzero(np.isfinite(y[:, 0]) & np.isnan(b[:, 0]))
    for t in np.split(
        new,
        np.flatnonzero((np.diff(new) > 3) | (norm(np.diff(y[new], axis=0)) > 85)) + 1,
    ):
        if not len(t):
            continue
        left, right = t[0], t[-1]
        if left > 0 and norm(b[left - 1] - y[left]) <= 38:
            left -= 1
        if right + 1 < len(b) and norm(b[right + 1] - y[right]) <= 38:
            right += 1
        speed = norm(y[right] - y[left]) / max(1, right - left)
        offset = y[t, None] - p[t, :, :2]
        h = p[t, :, 2]
        on_body = (
            (abs(offset[:, :, 0]) < 0.27 * h)
            & (offset[:, :, 1] > -1.12 * h)
            & (offset[:, :, 1] < 0.08 * h)
        ).any(1)
        if night:
            reject = len(t) < 2 or infer(t, y[t], p[t])[2].mean() <= 0
        else:
            reject = on_body.mean() > 0.55 or (
                speed < 5
                and (
                    len(t) > 3
                    or on_body.mean() > 0.22
                    or left == t[0]
                    and right == t[-1]
                )
            )
        if reject:
            y[t] = np.nan
            src[t] = ""


def check_edges(b, y, src):
    # Reject a new run if it creates a physically implausible adjacent transition.
    new = np.flatnonzero(np.isfinite(y[:, 0]) & np.isnan(b[:, 0]))
    reject = []
    for t in np.split(new, np.flatnonzero(np.diff(new) > 1) + 1):
        if not len(t):
            continue
        near = y[max(0, t[0] - 1) : t[-1] + 2]
        if (norm(np.diff(near, axis=0)) > 55).any():
            reject.extend(t)
    if reject:
        y[reject] = np.nan
        src[reject] = ""


def export(m, rows, y, src, p, air):
    known = np.isfinite(y[:, 0])
    # Actor slot lasts one frame, never a roster ID.
    for r, event in zip(rows, turns(y, p, air), strict=True):
        r.update(
            actor_slot="", collective_vote="", actor_x_px="", actor_y_px="", turn=event
        )
        if r["state"] == "short_gap":
            r.update(state="unresolved", estimated_x_px="", estimated_y_px="")
    a = np.flatnonzero(known & ~air)
    for t in np.split(a, np.flatnonzero(np.diff(a) > 1) + 1):
        if len(t) < 4:
            continue
        _, slot, vote = infer(t, y[t], p[t])
        for i, j, w in zip(t, slot, vote):
            rows[i]["actor_slot"] = int(j) if j >= 0 else ""
            rows[i]["collective_vote"] = round(float(w), 4)
            if j >= 0 and rows[i]["state"] != "possible_contact":
                rows[i]["state"] = "possible_carry"
            elif rows[i]["state"] == "possible_carry":
                rows[i]["state"] = "free_or_unknown"
    for i in np.flatnonzero(src != ""):
        r = rows[i]
        r.update(
            source=src[i],
            x_px=int(y[i, 0]),
            y_px=int(y[i, 1]),
            projection="unverified",
            estimated_x_px="",
            estimated_y_px="",
            state="possible_carry" if r["actor_slot"] != "" else "free_or_unknown",
        )
        if air[max(0, i - 3) : i + 4].any():
            r.update(state="flight_boundary", projection="blocked")
    for i, r in enumerate(rows):
        if r["state"] == "flight_boundary":
            r["actor_slot"] = ""
        if r["actor_slot"] != "":
            px, py = p[i, r["actor_slot"], :2]
            r.update(actor_x_px=round(px, 2), actor_y_px=round(py, 2))
    for a, b in pairwise(np.flatnonzero(known)):
        if not 1 < b - a <= 11 or a < 1 or b + 1 >= len(y):
            continue
        t = np.arange(a - 1, b + 2)
        if (
            air[t].any()
            or any(rows[j]["state"] == "flight_boundary" for j in t)
            or not known[[a - 1, b + 1]].all()
        ):
            continue
        result = bridge(t, y[[a - 1, a, b, b + 1]], p[t])
        if result is None:
            continue
        est, kind = result
        for i, pt in enumerate(est, a + 1):
            rows[i].update(
                state=kind,
                estimated_x_px=round(pt[0], 2),
                estimated_y_px=round(pt[1], 2),
            )
    with (ROOT / f"M38_{m}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(m):
    rows, b, air = load(m)
    p = np.load(OLD / f"people-{m}.npy")
    obs = np.load(ROOT / f"small-{m}.npy")
    tracks = {"m37": b}
    raw, origin = track(m, b, air, p, True, True, False)
    extend(raw, origin, air, obs)
    tracks["unrestricted"] = raw
    for label, extra, context, agents in [
        ("visual", False, False, p),
        ("small", True, False, p),
        ("shift", True, True, np.roll(p, 750, axis=0)),
        ("joint", True, True, p),
    ]:
        y, src = track(m, b, air, agents, extra, context)
        tracks[label] = y.copy()
        if extra and m != "117092":
            extend(y, src, air, obs)
        tracks[label + "_full"] = y.copy()
        if context:
            screen(b, y, src, agents, m == "117092")
            tracks[label + "_safe"] = y.copy()
    check_edges(b, y, src)
    tracks["selected"] = y
    if not np.array_equal(y[air], b[air], equal_nan=True):
        raise ValueError("Flight changed")
    export(m, rows, y, src, p, air)
    np.savez(ROOT / f"arms-{m}.npz", **tracks)
    print(m, flush=True)


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
