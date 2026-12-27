"""Score local path hypotheses, protect earlier flights and resolve competing intervals."""

import itertools
import sys

import numpy as np

from scripts.m37_view import point
from scripts.m38_agents import norm
from scripts.m39_review import conflicts
from scripts.m311_patches import ROOT, source
from scripts.m311_paths import candidates


def elongated(y):
    # A shirt or sock often continues visibly beyond the compact bright center.
    # Test radial corridors in luma, using a patch-relative threshold.
    outer = np.concatenate([y[:, :5, :], y[:, -5:, :]], 1)
    bg = np.median(outer, axis=(1, 2))
    high = y[:, 14:19, 14:19].mean((1, 2))
    cut = bg + np.maximum(18, 0.4 * (high - bg))
    angles = np.arange(24) * np.pi / 12
    r = np.arange(4, 16)[:, None]
    x = np.rint(16 + r * np.cos(angles)).astype(int)
    h = np.rint(16 + r * np.sin(angles)).astype(int)
    return (y[:, h, x] > cut[:, None, None]).mean(1).max(1)


def windows(paths, evidence, base, residual):
    width = 11
    i = np.arange(len(paths) - width + 1)
    i = i[paths[i, 0] == paths[i + width - 1, 0]]
    for start in range(0, len(i), 5000):
        a = i[start : start + 5000, None] + np.arange(width)
        p = paths[a]
        t = p[:, :, 1].astype(int)
        xy = p[:, :, 2:4]
        h = t - t.mean(1, keepdims=True)
        mat = np.stack([np.ones_like(h), h, h * h], axis=2)
        coef = np.linalg.pinv(mat) @ xy
        err = norm(mat @ coef - xy)
        speed = norm(coef[:, 1])
        travel = norm(xy[:, -1] - xy[:, 0])
        density = 10 / (t[:, -1] - t[:, 0])
        dist = norm(xy - base[t])
        match = (dist <= 6).sum(1)
        rival = (dist > 8).sum(1)
        quality = p[:, :, 4].mean(1)
        contrast, rise, noise, light, grass, size = evidence[a].mean(1).T
        # Isolated moving highlights with little extra bright content nearby.
        clean = (
            (light < 0.052)
            & (rise > 37)
            & (contrast > 43)
            & (noise < 21)
            & (size >= 3)
            & (size <= 34)
        )
        stable = (
            (err.mean(1) < 2.2)
            & (err.max(1) < 5.5)
            & (density >= 0.70)
            & (norm(coef[:, 2]) < 1.35)
        )
        fast = (speed >= 5) & (travel >= 45)
        strong = (
            clean
            & (quality >= 78)
            & (grass > 0.51)
            & (speed >= 2.4)
            & ((noise < 8) | fast | (quality >= 97))
        )
        anchor = (
            (match >= 3)
            & (speed >= 1.6)
            & (contrast > 34)
            & (rise > 26)
            & (light < 0.09)
            & (noise < 20)
        )
        # Allow near-zero apparent speed at the apex. Require downward curvature,
        # motion on both sides and high contrast for non-grass backgrounds.
        sky = (
            (coef[:, 2, 1] > 0.055)
            & (coef[:, 2, 1] < 0.72)
            & (quality >= 86)
            & (rise > 64)
            & (noise < 14)
            & (light < 0.08)
            & (travel > 19)
            & (size >= 4)
            & (p[:, :, 5].sum(1) >= 5)
        )
        slow = (
            (speed >= 1.2)
            & (contrast > 76)
            & (rise > 65)
            & (quality > 95)
            & (light < 0.02)
            & (grass > 0.76)
            & (noise < 16)
            & (err.mean(1) < 1.4)
        )
        good = stable & (anchor | strong | sky | slow)
        if residual is not None:
            unrelated = residual[a].mean(1)
            isolated = (unrelated < 0.115) | (
                (quality > 92)
                & (light < 0.015)
                & (grass > 0.93)
                & (size > 12)
                & ((contrast > 94) | (noise < 14))
            )
            good &= isolated & ((grass > 0.90) | (noise < 7) | sky)
        score = (
            quality / 100
            + 0.3 * fast
            + 0.22 * sky
            + 0.06 * match
            - 0.08 * err.mean(1)
            - 1.5 * light
            + 0.18 * density
        )
        for j in np.flatnonzero(good):
            yield (
                float(score[j]),
                a[j],
                bool(sky[j]),
                bool(strong[j] and fast[j]),
                int(rival[j]),
                int(match[j]),
            )


def propose(p, evidence, base, residual=None):
    score = np.zeros(len(p))
    sky = np.zeros(len(p), bool)
    force = sky.copy()
    for q, a, flight, fast, rival, match in windows(p, evidence, base, residual):
        if rival and not fast and not flight:
            continue
        score[a] = np.maximum(score[a], q)
        sky[a] |= flight
        force[a] |= fast
    idx = np.flatnonzero(score > 0)
    for a in np.split(
        idx, np.flatnonzero((np.diff(idx) > 1) | (np.diff(p[idx, 0]) != 0)) + 1
    ):
        if len(a) < 11:
            continue
        t = p[a, 1].astype(int)
        u = p[a, 2:4]
        # A sky hypothesis needs a longer consistent arc, or a link to known ball observations.
        features = evidence[a]
        contrast, rise, noise, light, grass, _size = features.mean(0)
        # Confirm vertical curvature on a longer support to avoid false flight tags.
        h = t - t.mean()
        mat = np.c_[np.ones(len(a)), h, h * h]
        c = np.linalg.lstsq(mat, u, rcond=None)[0]
        high = bool(
            sky[a].any()
            and 0.035 < c[2, 1] < 0.75
            and np.ptp(u[:, 1]) >= 28
            and np.median(norm(mat @ c - u)) < 7
        )
        d = norm(u - base[t])
        hit = (d <= 6).sum()
        if not high and grass < 0.48:
            continue
        if (
            hit < 3
            and not high
            and (
                light > 0.025
                or contrast < 75
                or noise > 21
                or rise < 60
                or grass < 0.74
            )
        ):
            continue
        if hit < 3 and high and (rise < 80 or noise > 11 or light > 0.035):
            continue
        if high and hit < 3 and (len(a) < 17 or np.ptp(u[:, 1]) < 32):
            continue
        if hit < 3 and len(a) < 14 and not (force[a].all() and score[a].mean() > 1.35):
            continue
        yield float(score[a].mean() + 0.02 * min(len(a), 25)), a, high, force[a]


def select(base, protected, p, evidence, old, options, replace):
    out = base.copy()
    ids = np.full(len(base), -1, int)
    air = np.zeros(len(base), bool)
    for score, a, flight, force in sorted(options, key=lambda q: -q[0]):
        t = p[a, 1].astype(int)
        u = p[a, 2:4]
        dist = norm(base[t] - u)
        clash = dist > 8
        if protected[t[0] : t[-1] + 1].any() or (ids[t[0] : t[-1] + 1] >= 0).any():
            continue
        if clash.any():
            if not replace or not force[clash].all() or score < 1.44:
                continue
            z = old[t[clash]]
            # Static background drift, a diffuse highlight, or a busy silhouette.
            if not ((z[:, 1] < 28) | (z[:, 3] > 0.055)).mean() >= 0.6:
                continue
            if evidence[a, 1].mean() < z[:, 1].mean() + 22:
                continue
        take = np.isnan(dist) | clash
        if not take.any():
            continue
        changed = t[take]
        if (
            not flight
            and not (dist <= 6).any()
            and np.ptp(u[:, 0]) + np.ptp(u[:, 1]) < 24
        ):
            continue
        if not flight and (dist <= 6).any():
            take &= (
                (evidence[a, 3] < 0.064) & (evidence[a, 2] < 15) & (evidence[a, 1] > 32)
            )
        changed = t[take]
        if not len(changed):
            continue
        if clash.any():
            # Clear only immediately adjacent, inconsistent weak marks. Leave a break
            # instead of switching to the rival object at a path endpoint.
            near = np.unique(
                np.clip(changed[:, None] + np.arange(-3, 4), 0, len(out) - 1)
            )
            near = near[
                np.isfinite(base[near, 0]) & ~protected[near] & (ids[near] == -1)
            ]
            span = abs(near[:, None] - t)
            far = (norm(base[near, None] - u) > 55 * np.maximum(1, span)) & (span <= 3)
            weak = (old[near, 1] < 35) | (old[near, 3] > 0.06) | (old[near, 2] > 18)
            clear = near[far.any(1) & weak]
            out[clear] = np.nan
            ids[clear] = -2
        out[changed] = u[take]
        ids[changed] = a[take]
        air[changed] = flight
    # Prune against both neighbours until no new discontinuity remains.
    trim(base, out, ids)
    # Do not withdraw anything for a path that failed to survive resolution.
    for i in np.flatnonzero(ids == -2):
        if not (ids[max(0, i - 3) : i + 4] >= 0).any():
            out[i] = base[i]
            ids[i] = -1
    trim(base, out, ids)
    return out, ids, air & (ids >= 0)


def trim(base, out, ids):
    original = set(conflicts(base))
    while True:
        bad = set(conflicts(out)) - original
        if not bad:
            break
        remove = [j for pair in bad for j in pair if ids[j] >= 0]
        if not remove:
            raise ValueError("Invalid baseline")
        out[remove] = base[remove]
        ids[remove] = -1


def reject_background(base, y, ids, old, protected):
    # Only extend a rejection through a contiguous, slow, diffuse rival
    # that has already lost to another measured trajectory.
    i = np.flatnonzero(np.isfinite(base[:, 0]) & ~protected)
    split = (np.diff(i) > 1) | (norm(np.diff(base[i], axis=0)) > 4)
    mask = np.zeros(len(y), bool)
    for t in np.split(i, np.flatnonzero(split) + 1):
        if len(t) < 20 or (ids[t] >= 0).sum() < 5:
            continue
        if norm(np.ptp(base[t], axis=0)) > 38 or (old[t, 3] > 0.14).mean() < 0.8:
            continue
        mask[t[ids[t] == -1]] = True
    ids[mask] = -2
    y[mask] = np.nan
    return mask


def bridge_one(y, idx, air, p, pool, protected):
    # Only an original detector peak may turn a one-frame gap into an observation.
    winners = np.flatnonzero(idx >= 0)
    support = np.full(len(y), -1, int)
    for a, b in itertools.pairwise(winners):
        i = a + 1
        if (
            b - a != 2
            or protected[i]
            or np.isfinite(y[i, 0])
            or p[idx[a], 0] != p[idx[b], 0]
        ):
            continue
        mid = (y[a] + y[b]) / 2
        d = norm(pool[i, :, :2] - mid)
        near = (d <= 5) & (pool[i, :, 2] >= 42)
        if not near.any():
            continue
        j = np.argmax(np.where(near, pool[i, :, 2] - 8 * d, -np.inf))
        if max(norm(pool[i, j, :2] - y[a]), norm(pool[i, j, :2] - y[b])) > 45:
            continue
        y[i] = pool[i, j, :2]
        support[i] = j
        air[i] = air[a] and air[b]
    return support


def run(m):
    rows, base, p, marks = source(m)
    with np.load(ROOT / f"evidence-{m}.npz") as z:
        np.testing.assert_equal(marks, z["marks"])
        features = z["x"]
    protected = np.array(
        [
            r["state"] in ("flight_gap", "flight_boundary", "possible_flight")
            or r["decision"] == "replace"
            for r in rows
        ]
    )
    residual = np.load(ROOT / f"residual-{m}.npy")
    # Previously rejected body/lighting candidates cannot be reinstated by a new path.
    rejected = np.array(
        [
            point(r, "previous_") if r["decision"] == "withdraw" else [np.nan, np.nan]
            for r in rows
        ]
    )
    t = p[:, 1].astype(int)
    banned = norm(p[:, 2:4] - rejected[t]) <= 10

    def allowed(option):
        return not banned[option[1]].any()

    loose = list(propose(p, features[: len(p)], base))
    raw, _, _ = select(
        base, protected, p, features, features[len(p) :], filter(allowed, loose), True
    )
    options = list(propose(p, features[: len(p)], base, residual))
    with np.load(ROOT / f"patches-{m}.npz") as z:
        np.testing.assert_equal(marks, z["marks"])
        luma = z["yuv"][:, :1089].reshape(-1, 33, 33)
    options = [
        opt for opt in options if allowed(opt) and elongated(luma[opt[1]]).mean() < 0.60
    ]
    args = (base, protected, p, features, features[len(p) :], options)
    fill, _, _ = select(*args, False)
    y, idx, air = select(*args, True)
    print(
        m,
        len(options),
        sum(idx >= 0),
        sum((idx >= 0) & np.isfinite(base[:, 0])),
        sum(air),
        flush=True,
    )
    linked = y.copy()
    background = reject_background(base, y, idx, features[len(p) :], protected)
    pool = candidates(m)
    pool[:, :, 2][norm(pool[:, :, :2] - rejected[:, None]) <= 10] = 0
    support = bridge_one(y, idx, air, p, pool, protected)
    if set(conflicts(y)) - set(conflicts(base)):
        raise ValueError("New jump")
    np.savez(
        ROOT / f"arms-{m}.npz",
        base=base,
        background=background,
        linked=linked,
        support=support,
        raw=raw,
        fill=fill,
        selected=y,
        idx=idx,
        air=air,
        protected=protected,
    )


if __name__ == "__main__":
    for m in sys.argv[1:]:
        run(m)
