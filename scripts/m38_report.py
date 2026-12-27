"""Frozen-reference regression and separate masked-position challenge."""

import csv
import json
from collections import Counter

import numpy as np

from scripts.m37_report import MATCHES, refs, score
from scripts.m38_track import OLD, ROOT, bridge, load, norm, point


def hidden(rows, people):
    # Disjoint 11-frame blocks, never cross a reference window or missing label.
    seq = []
    counts = Counter()
    for r in rows:
        i = int(r["frame"])
        if r["state"] != "visible":
            seq = []
            continue
        if seq and (
            int(seq[-1]["frame"]) != i - 1
            or seq[-1]["window"] != r["window"]
            or seq[-1].get("group") != r.get("group")
        ):
            seq = []
        seq.append(r)
        if len(seq) != 11:
            continue
        t = np.arange(i - 10, i + 1)
        pts = np.array([point(a) for a in seq])
        d = np.array([float(a["diameter_px"]) for a in seq[2:-2]])
        seq = []
        counts["windows"] += 1
        ends = pts[[0, 1, -2, -1]]
        line = np.linspace(ends[1], ends[2], 9)[1:-1]
        counts["linear_all"] += int((norm(line - pts[2:-2]) <= d).sum())
        result = bridge(t, ends, people[t])
        if result is None:
            continue
        est, kind = result
        counts[kind] += 1
        counts["accepted_frames"] += 7
        smooth = bridge(t, ends, np.full_like(people[t], np.nan))[0]
        for name, a in [("linear", line), ("smooth", smooth), ("agent", est)]:
            counts[name] += int((norm(a - pts[2:-2]) <= d).sum())
    return dict(counts)


def evaluate(m):
    rows = refs(m)
    z = np.load(ROOT / f"arms-{m}.npz")
    initial, b, air = load(m)
    with (ROOT / f"M38_{m}.csv").open() as f:
        actual = list(csv.DictReader(f))
    y = np.array([point(r) for r in actual])
    np.testing.assert_equal(y, z["selected"])
    frozen = air | np.isfinite(b[:, 0])
    np.testing.assert_equal(y[frozen], b[frozen])
    est = np.array([point(r, "estimated_") for r in actual])
    for i, (r, old) in enumerate(zip(actual, initial, strict=True)):
        if any(r[k] != old[k] for k in ("frame", "ms", "pts", "time_base")):
            raise ValueError("Clock")
        if air[i] and any(r[k] != old[k] for k in old):
            raise ValueError("Flight modified")
        if bool(r["source"]) != np.isfinite(y[i]).all() or bool(
            r["estimated_x_px"]
        ) != r["state"].endswith("_gap"):
            raise ValueError("Bad state")
        if np.isfinite(est[i]).any() and np.isfinite(y[i]).any():
            raise ValueError("Mixed evidence")
    pred = np.load(f"runs/m36/pred-{m}.npz")["x"]
    small = np.load(ROOT / f"small-{m}.npy")
    for i in np.flatnonzero(~frozen & np.isfinite(y[:, 0])):
        pool = pred[i] if actual[i]["source"] == "visual" else small[i, :, :2]
        if not (pool == y[i]).all(1).any():
            raise ValueError("Missing visual evidence")
    metrics = {}
    for k in z.files:
        r = score(rows, z[k])
        metrics[k] = {
            key: r[key]
            for key in ("hits", "wrong", "abstained_visible", "precision", "recall")
        }
        metrics[k]["proposals"] = int(np.isfinite(z[k][:, 0]).sum())
    return {
        "visible": r["visible"],
        "negative": r["negative"],
        "frames": len(y),
        "scores": metrics,
        "states": dict(Counter(r["state"] for r in actual)),
        "turns": dict(Counter(r["turn"] for r in actual if r["turn"])),
        "masked": hidden(rows, np.load(OLD / f"people-{m}.npy")),
        "estimated_only": score(rows, est)["hits"],
        "estimated_wrong": score(rows, est)["wrong"],
    }


if __name__ == "__main__":
    print(json.dumps({m: evaluate(m) for m in MATCHES}, indent=2, allow_nan=False))
