"""Offline, label-free ball tracking in native pixels. Never interpolate output gaps."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from scripts.check117092 import digest
from scripts.m3_color import edge

TRACK_HASH = "ca8cecd77e7279ba619f923556a184cfc5389ee463ef3eaf62f0a81b8f15b2f5"


def load_inputs(root, tracks):
    if digest(tracks) != TRACK_HASH:
        raise ValueError("Expected pinned M2.2 automatic detections")
    with tracks.open() as stream:
        people = list(map(json.loads, stream))
    if len(people) != 6000 or any(
        (r["frame"], r["pts"], r["time_base"]) != (t, t * 3600, "1/90000")
        for t, r in enumerate(people)
    ):
        raise ValueError("Misaligned M2 clock")
    a, b = [np.load(root / name) for name in ("clean.npy", "color.npy")]
    for arr, n in ((a, 21), (b, 12)):
        if (
            arr.shape != (6000, 100, n)
            or not np.isfinite(arr).all()
            or np.any(arr[:, :, :2] < 0)
            or np.any(arr[:, :, :2] >= [3840, 1906])
        ):
            raise ValueError("Invalid candidate array")
    return a, b, people


def rank(a, b, people):
    adj = np.array(
        [
            np.where(cdist(aa[:, :2], bb[:, :2]) < 3, bb[:, 2], 0).max(1)
            for aa, bb in zip(a, b)
        ]
    )
    pen = np.zeros(a.shape[:2])
    x, y = a[:, :, :2].astype(int).transpose(2, 0, 1)
    s = (
        0.55 * a[:, :, 2]
        + 0.3 * adj
        + 0.15 * a[:, :, 20]
        - 0.45 * a[:, :, [10, 13, 16, 19]].mean(2)
        - np.maximum(0, a[:, :, 4] - 205) * 0.9
    )
    s -= np.clip((edge(x) - y - 7) * 2, 0, 120)
    s -= np.clip(14 - a[:, :, 6], 0, 20) * 0.6
    near = np.zeros_like(s)
    shoe = np.zeros_like(s)
    for t, row in enumerate(people):
        b = np.array([d["xyxy_px"] for d in row["detections"]])
        if len(b):
            u, v, r, w = b.T
            h = w - v
            xx, yy = x[t, :, None], y[t, :, None]
            inside = (
                (xx > u - 0.03 * h)
                & (xx < r + 0.03 * h)
                & (yy > v - 0.04 * h)
                & (yy < w + 0.05 * h)
            )
            pen[t] = inside.any(1) * 40
            dx = abs((u + r) / 2 - x[t, :, None]) / h
            dy = (w - y[t, :, None]) / h
            near[t] = np.hypot(dx, dy).min(1)
            shoe[t] = ((dx < 0.25) & (dy > 0.045) & (dy < 0.55)).any(1)
    s -= pen * 0.9
    # Penalize recurring high-contrast objects across distinct 2 s windows.
    hist = np.zeros((954, 1920), np.float32)
    for t in range(0, len(a), 50):
        local = np.zeros_like(hist)
        sl = slice(t, t + 50)
        m = s[sl] > 45
        local[y[sl][m] // 2, x[sl][m] // 2] = 1
        hist += cv2.dilate(local, np.ones((5, 5), np.uint8))
    freq = hist[y // 2, x // 2]
    s -= np.clip(freq - 4, 0, 16) * 8
    points = np.asarray(
        json.loads(Path("profiles/117092-pitch.json").read_text())["points"]
    )
    lower = sorted((u, v) for h, j, u, v in points if j == 68)
    s -= np.clip((y - np.interp(x, *zip(*lower)) + 4) * 5, 0, 160)
    s[x == 0] = -999
    s -= np.clip(12 * (near - 2.5), 0, 55)
    s -= shoe * 16
    s -= np.clip((150 - a[:, :, 4]) * 0.6, 0, 30)
    s -= np.clip((a[:, :, 3] - 6) * 3, 0, 20)
    return s


def path(a, score, k=25, skip=4, stride=1, threshold=28):
    n = len(a)
    k = min(a.shape[1], k)
    order = np.argsort(-score, axis=1)[:, :k]
    top = np.take_along_axis(score, order, axis=1)
    loc = a[np.arange(n)[:, None], order, :2]
    # Dynamic programming with a fresh start available at every timestep.
    best = np.zeros((n, k))
    velocity = np.zeros((n, k, 2))
    prev = np.full((n, k, 2), -1, int)
    finished = np.zeros(n + 1)
    end = np.full((n + 1, 2), -1, int)
    for i in range(n):
        base = finished[i] - 5.5
        best[i] = base
        for dt in range(1, min(i, skip) + 1):
            j = i - dt
            dist = cdist(loc[j], loc[i])
            residual = cdist(loc[j] + velocity[j] * dt, loc[i])
            penalty = (0.07 * dist + 0.27 * residual) / (
                stride * (1 + 0.45 * (dt - 1))
            ) + 0.68 * (dt - 1)
            cost = np.where(
                dist <= 40 * dt * stride, best[j, :, None] - penalty, -np.inf
            )
            idx = cost.argmax(0)
            val = cost[idx, np.arange(k)]
            ok = val > best[i]
            prev[i, ok, 0] = j
            prev[i, ok, 1] = idx[ok]
            best[i, ok] = val[ok]
            velocity[i, ok] = (
                0.25 * velocity[j, idx[ok]] + 0.75 * (loc[i, ok] - loc[j, idx[ok]]) / dt
            )
        best[i] += np.clip((top[i] - threshold) / 23, -4, 3.8)
        p = best[i].argmax()
        if best[i, p] > finished[i]:
            finished[i + 1] = best[i, p]
            end[i + 1] = [i, p]
        else:
            finished[i + 1] = finished[i]
            end[i + 1] = end[i]
    result = np.full(n, -1, int)
    i, j = end[-1]
    while i >= 0:
        result[i] = order[i, j]
        i, j = prev[i, j] if prev[i, j, 0] >= 0 else end[i]
    return result


def positions(a, indices):
    return np.where(indices[:, None] >= 0, a[np.arange(len(a)), indices, :2], np.nan)


def export(out, a, score, idx):
    with out.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["frame", "ms", "pts", "time_base", "state", "x_px", "y_px", "score_raw"]
        )
        for t, j in enumerate(idx):
            row = [t, 40 * t, 3600 * t, "1/90000"]
            if j < 0:
                w.writerow(row + ["unresolved", "", "", ""])
            else:
                x, y = a[t, j, :2]
                w.writerow(
                    row + ["candidate", int(x), int(y), round(float(score[t, j]), 3)]
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("root", "tracks", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    a, b, people = load_inputs(args.root, args.tracks)
    score = rank(a, b, people)
    export(args.out, a, score, path(a, score))
