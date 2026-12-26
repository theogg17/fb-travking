"""Development-only diagnostics. Never import labels from the tracking pipeline."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator

from scripts.check117092 import LABEL_HASH, digest, parse
from scripts.m3_track import load_inputs, path, positions, rank
from scripts.pitch import Field, load

HALVES = [
    "fbf0021c18fa4f1651d091e11672abd162c8e0430860e448f7991f8264f533ae",
    "4386867faad252e304609fc35740abce013eb0a155ae358d8940273b228bc0db",
]


def align(data):
    mot = data / "117092.txt"
    if digest(mot) != LABEL_HASH:
        raise ValueError("Wrong MOT")
    boxes = parse(np.loadtxt(mot, delimiter=","))
    feet = np.stack([boxes[:, :, [0, 2]].mean(2), boxes[:, :, 3]], 2)
    points = load()[0]
    field = Field(points)
    players = np.vstack(
        [field(a) for a in np.array_split(feet.reshape(-1, 2), 40)]
    ).reshape(6000, 22, 2) - [52.5, 34]

    def scan(z, offsets, step):
        f = np.arange(0, 6000, step)
        values = []
        for off in np.array_split(offsets, 20):
            diff = z[off[:, None] + f][:, :, None, :] - players[f]
            values.extend(
                np.nanmean(np.hypot(diff[..., 0], diff[..., 1]).min(2).clip(0, 10), 1)
            )
        j = np.nanargmin(values)
        return [round(float(values[j]), 4), int(offsets[j])]

    overview = {}
    for half, sha in zip(("1st", "2nd"), HALVES):
        ref = data / f"117092_{half}_ball.npz"
        if digest(ref) != sha:
            raise ValueError("Wrong ball file")
        with np.load(ref) as r:
            z = np.c_[r["x"], r["y"]]
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            overview[f"{half}/{sx}/{sy}"] = scan(
                z * [sx, sy], np.arange(0, len(z) - 5999, 25), 50
            )
        if half == "1st":
            offset = overview["1st/1/1"][1]
            overview["refined_1st/1/1"] = scan(
                z, np.arange(offset - 40, offset + 41), 5
            )
            centers = RBFInterpolator(points[:, :2], points[:, 2:])(
                z[9000:15000] + [52.5, 34]
            )
    return centers, overview


def metrics(xy, points):
    idx = points[:, 0].astype(int)
    d = np.linalg.norm(xy[idx] - points[:, 1:3], axis=1)
    ok = d <= points[:, 3]
    emitted = np.isfinite(d)
    return {
        "hits": int(ok.sum()),
        "missed_location": int((emitted & ~ok).sum()),
        "abstained": int((~emitted).sum()),
        "emitted_total": int(np.isfinite(xy[:, 0]).sum()),
    }


def evaluate(root, tracks, labels, data):
    p = np.loadtxt(labels, delimiter=",", skiprows=1, ndmin=2)
    if (
        p.shape != (31, 4)
        or not np.isfinite(p).all()
        or not np.isin(p[:, 0], np.arange(0, 6000, 100)).all()
        or len(np.unique(p[:, 0])) != 31
        or (p[:, 3] <= 0).any()
    ):
        raise ValueError("Expected 31 pilot points")
    idx = p[:, 0].astype(int)
    a, b, people = load_inputs(root, tracks)
    score = rank(a, b, people)
    result = {"points_sha256": digest(labels), "n": len(p)}
    for key, c, s in [
        ("contrast", a, a[:, :, 2]),
        ("color", b, b[:, :, 2]),
        ("fusion", a, score),
    ]:
        order = np.argsort(-np.where(c[:, :, 0] > 0, s, -np.inf), axis=1)
        top = positions(c, order[:, 0])
        top[top[:, 0] == 0] = np.nan
        d = np.linalg.norm(c[idx[:, None], order[idx], :2] - p[:, None, 1:3], axis=2)
        result[key] = {
            **metrics(top, p),
            "top6": int((d[:, :6].min(1) <= p[:, 3]).sum()),
            "top100": int((d.min(1) <= p[:, 3]).sum()),
        }
    if (root / "y.jsonl").exists():
        with (root / "y.jsonl").open() as f:
            raw = dict(map(json.loads, f))
        if sorted(raw) != list(range(0, 6000, 50)):
            raise ValueError("Incomplete ONNX")
        out = np.full((6000, 2), np.nan)
        for t, rows in raw.items():
            if rows:
                out[t] = rows[0][:2]
        result["onnx_120_frames"] = {
            **metrics(out, p),
            "top6": sum(
                any(np.hypot(u - x, v - y) <= d for u, v, *_ in raw[t])
                for t, x, y, d in p
            ),
        }
    for stride, q in [(5, 28), (1, 20), (1, 36), (1, 43), (1, 28)]:
        sub = a[::stride]
        xy = np.full((6000, 2), np.nan)
        xy[::stride] = positions(
            sub, path(sub, score[::stride], stride=stride, threshold=q)
        )
        result[f"path_{25 // stride}Hz_{q}"] = metrics(xy, p)
    result["selected_half_hits"] = [
        metrics(xy, g)["hits"] for g in (p[idx < 3000], p[idx >= 3000])
    ]
    if data:
        centers, result["alignment_cost_m_and_index"] = align(data)
        result["diagnostic_only_within_50px"] = int(
            (np.linalg.norm(xy - centers, axis=1) <= 50).sum()
        )
        result["pilot_points_within_50px"] = int(
            (np.linalg.norm(p[:, 1:3] - centers[idx], axis=1) <= 50).sum()
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "tracks", "labels"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--data", type=Path)
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2, allow_nan=False))
