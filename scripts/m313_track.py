"""Offline visual trajectories. No reference imports or camera-dependent ID rules."""

import itertools

import cv2
import numpy as np

from scripts.m37_people import associate
from scripts.m38_agents import bridge


def people(frames, n):
    bg = np.median(frames[::8], axis=0).astype("uint8")
    blobs = []
    for im in frames:
        mask = cv2.morphologyEx(
            (cv2.absdiff(im, bg) > 14).astype("uint8"),
            cv2.MORPH_CLOSE,
            np.ones((4, 2), np.uint8),
        )
        stats = cv2.connectedComponentsWithStats(mask)[2][1:]
        l, t, w, h, a = stats.T
        ok = (h >= 5) & (w >= 2) & (w <= h * 1.35) & (a >= 10) & (h <= 45)
        j = np.flatnonzero(ok)
        j = j[np.argsort(-a[j])[:32]]
        blobs.append(np.c_[4 * l + 2 * w, 4 * (t + h), 4 * h][j])
    p = associate(blobs).repeat(4, axis=0)[:n]
    p[:, :, :2] += (np.arange(n) % 4)[:, None, None] * p[:, :, 3:]
    return p


def prior(xy, actors):
    valid = np.isfinite(actors).all(2)
    a = np.nan_to_num(actors)
    delta = xy[:, :, None] - a[:, None, :, :2]
    dist = np.linalg.norm(delta, axis=-1)
    h = np.maximum(1, a[:, None, :, 2])
    vel = a[:, None, :, 3:]
    weight = valid[:, None, :] * np.exp(-dist / (6 * h))
    vote = (delta * vel).sum(-1) / (
        np.maximum(dist, 1) * np.maximum(np.linalg.norm(vel, axis=-1), 2)
    )
    vote = (vote * weight).sum(2) / np.maximum(1, weight.sum(2))
    vote[valid.sum(1) < 6] = 0
    # A weak preference for nearby feet, penalty inside a moving torso.
    feet = ((dist < 0.7 * h) & valid[:, None, :]).any(2)
    torso = (
        (abs(delta[:, :, :, 0]) < 0.21 * h)
        & (delta[:, :, :, 1] < -0.27 * h)
        & (delta[:, :, :, 1] > -1.08 * h)
        & valid[:, None, :]
    ).any(2)
    return 0.05 * vote + 0.025 * feet - 0.12 * torso


def decode(xy, p, actors=None, threshold=0.36, opening=1.75):
    """Best path with explicit abstention, new starts and up to four missing frames."""
    n, k = p.shape
    if xy.shape != (n, k, 2) or not np.isfinite(p).all() or not np.isfinite(xy).all():
        raise ValueError("shape or value")
    ids = np.argsort(-p, axis=1, kind="stable")[:, :16]
    t = np.arange(n)
    x = xy[t[:, None], ids].astype(float)
    score = p[t[:, None], ids]
    k = ids.shape[1]
    reward = score - threshold
    if actors is not None:
        reward += prior(x, actors)
    reward[score < 0.055] = -np.inf
    total = np.full((n, k), -np.inf)
    pred = np.full((n, k), -1, int)
    velocity = np.zeros_like(x)
    active = np.zeros((n, k), bool)
    best = np.zeros(n + 1)
    end = np.full(n + 1, -1, int)
    for i in range(n):
        gain = np.full(k, best[i] - opening)
        pred[i] = end[i]
        for dt in range(1, min(i, 5) + 1):
            j = i - dt
            v = (x[i, :, None] - x[j]) / dt
            speed = np.linalg.norm(v, axis=2)
            err = np.linalg.norm(v - velocity[j], axis=2)
            penalty = (
                0.002 * speed
                + 0.15 * (dt - 1)
                + active[j] * np.minimum(0.83, 0.036 * err)
            )
            opt = total[j] - penalty
            opt[speed > 65] = -np.inf
            u = opt.argmax(1)
            cand = opt[np.arange(k), u]
            take = np.flatnonzero(cand > gain)
            gain[take] = cand[take]
            pred[i, take] = j * k + u[take]
            velocity[i, take] = v[take, u[take]]
            active[i, take] = True
        total[i] = gain + reward[i]
        z = total[i].argmax()
        if total[i, z] > best[i]:
            best[i + 1] = total[i, z]
            end[i + 1] = i * k + z
        else:
            best[i + 1] = best[i]
            end[i + 1] = end[i]
    out = np.full(n, -1, int)
    node = end[-1]
    while node >= 0:
        i, j = divmod(node, k)
        out[i] = ids[i, j]
        node = pred[i, j]
    return out


def estimates(y, actors):
    est = np.full_like(y, np.nan, dtype=float)
    why = np.full(len(y), "", dtype="U16")
    obs = np.flatnonzero(np.isfinite(y).all(1))
    for a, b in itertools.pairwise(obs):
        if 2 <= b - a <= 4 and a > 0 and b + 1 < len(y):
            anchors = y[[a - 1, a, b, b + 1]]
            if np.isfinite(anchors).all():
                t = np.arange(a - 1, b + 2)
                z = bridge(t, anchors, actors[t])
                if z is not None:
                    est[a + 1 : b], why[a + 1 : b] = z
    return est, why


def refine(xy, p, ids):
    """Reject weak isolated tracks. Recover only genuine peaks between motion anchors."""
    pick = ids.copy()
    t = np.flatnonzero(ids >= 0)
    y = xy[t, ids[t]]
    cuts = (
        np.flatnonzero(
            (np.diff(t) > 5)
            | (np.linalg.norm(np.diff(y, axis=0), axis=1) > 60 * np.diff(t))
        )
        + 1
    )
    for seg in np.split(t, cuts):
        if not len(seg):
            continue
        pts = xy[seg, ids[seg]]
        span = np.linalg.norm(np.ptp(pts, axis=0))
        confidence = p[seg, ids[seg]]
        if (span < 30 and np.mean(confidence) < 0.8) or (
            len(seg) < 15 and np.mean(confidence) < 0.77
        ):
            pick[seg] = -1
    t = np.flatnonzero(pick >= 0)
    y = xy[t, pick[t]]
    for i in range(1, len(t) - 2):
        a, b = t[i : i + 2]
        if not 2 <= b - a <= 9 or a - t[i - 1] > 3 or t[i + 2] - b > 3:
            continue
        vel = np.diff(y[i - 1 : i + 3], axis=0) / np.diff(t[i - 1 : i + 3])[:, None]
        if (
            np.linalg.norm(vel[1]) > 50
            or np.linalg.norm(vel - vel[1], axis=1).max() > 5
        ):
            continue
        for j in range(a + 1, b):
            dist = np.linalg.norm(xy[j] - (y[i] + (j - a) * vel[1]), axis=1)
            k = np.argmax(p[j] - 0.15 * dist)
            if dist[k] <= 4.5 and p[j, k] >= 0.035:
                pick[j] = k
    return pick


def adaptive(features, p):
    # Mean contrast at radius 3 relative to maximum at radii 2..9.
    contrast = features[:, :, 7:13]
    compact = contrast[:, :, 1] >= 0.65 * np.maximum(10, contrast.max(2))
    return np.clip(p + 0.36 - np.where(compact, 0.30, 0.42), 0, 1) * (p >= 0.055)
