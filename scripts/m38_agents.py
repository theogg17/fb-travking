"""Competing free ball and local carrier states on a candidate ball trajectory."""

import numpy as np
from scipy.spatial.distance import cdist


def norm(x):
    return np.linalg.norm(x, axis=-1)


def infer(t, u, p):
    """Return path utility, local actor slots (-1 free), and collective support.
    A slot is local to one frame. Link by predicted position, never by row number.
    """
    if (
        len(t) < 2
        or np.any(np.diff(t) <= 0)
        or len(p) != len(t)
        or p.shape[-1] != 5
        or not np.isfinite(u).all()
    ):
        raise ValueError("Invalid observations")
    valid = np.isfinite(p).all(2) & (p[:, :, 2] > 0)
    a = np.where(valid[:, :, None], p, 0.0)
    feet = a[:, :, :2]
    vel = a[:, :, 3:]
    h = np.maximum(a[:, :, 2], 1)
    delta = u[:, None] - feet
    dist = norm(delta)
    v = np.gradient(u, t, axis=0)
    rel = norm(v[:, None] - vel)
    # Following both teams at once provides a weak directional prior.
    weight = np.exp(-dist / (4 * h)) * valid
    align = (delta * vel).sum(-1) / (np.maximum(dist, 1) * np.maximum(norm(vel), 2))
    vote = np.where(
        valid.sum(1) >= 10, (weight * align).sum(1) / np.maximum(1, weight.sum(1)), 0
    )
    # Variable ball/foot separation, with a penalty for shadows locked onto shoes.
    radius = dist / h
    emission = 0.8 - np.abs(radius - 0.34) * 1.7 - 0.15 * rel
    emission[~valid | (radius > 0.9)] = -1e6
    likelihood = np.c_[np.zeros(len(t)), emission]
    best = likelihood[0].copy()
    pred = np.zeros_like(likelihood, dtype=int)
    cost = np.zeros((len(best), len(best)))
    cost[0, 1:] = 0.65
    cost[1:, 0] = 0.65
    for i, dt in enumerate(np.diff(t), 1):
        error = cdist(feet[i - 1] + vel[i - 1] * dt, feet[i]) / h[i, None, :]
        cost[1:, 1:] = np.minimum(2.5, 1.8 * error)
        options = best[:, None] - cost
        pred[i] = options.argmax(0)
        best = options.max(0) + likelihood[i]
    s = np.empty(len(t), int)
    s[-1] = best.argmax()
    for i in range(len(s) - 1, 0, -1):
        s[i - 1] = pred[i, s[i]]
    shoe = ((radius < 0.17) & (rel < 3) & valid).any(1).mean()
    utility = best.max() / len(t) + 0.55 * vote.mean() - 0.65 * shoe
    return float(utility), s - 1, vote


def bridge(t, u, p):
    """Bounded gap with two measured positions on each side. No inner ball observations."""
    if (
        len(t) < 5
        or not np.all(np.diff(t) == 1)
        or np.shape(u) != (4, 2)
        or not np.isfinite(u).all()
    ):
        raise ValueError("Bad endpoints")
    a, b, c, d = u
    dt = len(t) - 3
    q = np.linspace(0, 1, dt + 1)[:, None]
    line = b + (c - b) * q
    v = (c - b) / dt
    if norm(v) > 38 or max(norm(b - a - v), norm(d - c - v)) > 7:
        return None
    smooth = line + dt * q * (1 - q) * ((1 - q) * (b - a - v) - q * (d - c - v))
    if np.max(norm(smooth - line)) > 12:
        return None
    proposal = np.vstack([a, smooth, d])
    _, slot, _ = infer(t, proposal, p)
    if (slot[1:-1] >= 0).all():
        idx = np.arange(1, len(t) - 1)
        agent = p[idx, slot[idx], :2]
        residual = agent - ((1 - q) * agent[0] + q * agent[-1])
        if np.max(norm(residual)) < 10:
            return (smooth + 0.35 * residual)[1:-1], "carrier_gap"
    return smooth[1:-1], "motion_gap"


def turns(y, people, air):
    """High local velocity change, with separate body support. Never assert impact."""
    n = len(y)
    result = np.full(n, "", dtype="U32")
    for i in range(2, n - 2):
        local = y[i - 2 : i + 3]
        if not np.isfinite(local).all() or norm(np.diff(local, axis=0)).max() > 52:
            continue
        before = (y[i] - y[i - 2]) / 2
        after = (y[i + 2] - y[i]) / 2
        change = norm(before - after)
        if change < 7:
            continue
        a = people[i]
        h = a[:, 2]
        dx, dy = (a[:, :2] - y[i]).T
        nearby = ((abs(dx) < 0.38 * h) & (dy > -0.22 * h) & (dy < 1.15 * h)).any()
        if not nearby:
            result[i] = "turn_unattributed"
        elif air[i - 2 : i + 3].any():
            result[i] = "possible_aerial_contact"
        else:
            result[i] = "possible_touch"
    return result
